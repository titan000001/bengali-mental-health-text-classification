"""Shared BanglaBERT fine-tuning and local-only inference for BMHD."""
import numpy as np

from project import CONFIG


def normalize_texts(texts):
    # Use the same normalization for both training and inference.
    from normalizer import normalize
    return [normalize(str(text)) for text in texts]


def _encode_head_tail(tokenizer, texts, max_length):
    """Tokenize and keep the start and end of long inputs instead of dropping the tail."""
    encoded = tokenizer(
        texts, add_special_tokens=True, truncation=False, padding=False,
    )
    sequences = []
    for seq in encoded["input_ids"]:
        seq = [int(token) for token in seq]
        if len(seq) > max_length:
            half = max_length // 2
            seq = seq[:half] + seq[-(max_length - half):]
        sequences.append(seq)
    return sequences


def _pad_batch(sequences, max_len, pad_token_id):
    import torch
    input_ids = torch.tensor(
        [seq + [pad_token_id] * (max_len - len(seq)) for seq in sequences],
        dtype=torch.long,
    )
    attention_mask = torch.tensor(
        [[1] * len(seq) + [0] * (max_len - len(seq)) for seq in sequences],
        dtype=torch.long,
    )
    return input_ids, attention_mask


class BanglaBertClassifier:
    def __init__(self, model, tokenizer, max_length=256, batch_size=8):
        self.model = model
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.batch_size = batch_size
        self.classes_ = np.array([
            model.config.id2label[i] for i in range(model.config.num_labels)
        ])
        self.training_history = []
        self.best_epoch = None
        self.best_val_macro_f1 = None

    def decision_function(self, texts):
        """Return raw class logits, not calibrated probabilities or risk scores."""
        import torch
        texts = normalize_texts(texts)
        if not texts:
            return np.empty((0, len(self.classes_)))
        sequences = _encode_head_tail(self.tokenizer, texts, self.max_length)
        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = 0
        self.model.eval()
        scores = []
        device = next(self.model.parameters()).device
        with torch.inference_mode():
            for start in range(0, len(sequences), self.batch_size):
                batch = sequences[start:start + self.batch_size]
                max_len = max(len(seq) for seq in batch)
                input_ids, attention_mask = _pad_batch(batch, max_len, pad_token_id)
                input_ids = input_ids.to(device)
                attention_mask = attention_mask.to(device)
                with torch.autocast(device_type=device.type, dtype=torch.float16,
                                    enabled=device.type == "cuda"):
                    logits = self.model(
                        input_ids=input_ids, attention_mask=attention_mask,
                    ).logits
                scores.append(logits.float().cpu().numpy())
        return np.concatenate(scores)

    def predict(self, texts):
        return self.classes_[self.decision_function(texts).argmax(axis=1)]

    def save(self, path):
        self.model.config.bmhd_max_length = self.max_length
        self.model.config.bmhd_batch_size = self.batch_size
        self.model.save_pretrained(path, safe_serialization=True)
        self.tokenizer.save_pretrained(path)


def load_model(path):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    return BanglaBertClassifier(
        model, tokenizer, model.config.bmhd_max_length, model.config.bmhd_batch_size,
    )


def _evaluate_sequences(model, sequences, labels, batch_size, device, use_amp, pad_token_id):
    import torch
    from sklearn.metrics import accuracy_score, f1_score

    model.eval()
    order = list(range(len(sequences)))
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            index = order[start:start + batch_size]
            batch = [sequences[i] for i in index]
            max_len = max(len(seq) for seq in batch)
            input_ids, attention_mask = _pad_batch(batch, max_len, pad_token_id)
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            predictions.extend(logits.argmax(dim=-1).cpu().tolist())
    labels = list(labels)
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(
            labels, predictions, average="macro", zero_division=0,
        )),
        "weighted_f1": float(f1_score(
            labels, predictions, average="weighted", zero_division=0,
        )),
    }


def fit_model(texts, labels, validation=None):
    """Fine-tune BanglaBERT; optionally select the best epoch on a validation split."""
    import torch
    from torch.utils.data import DataLoader
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_cosine_schedule_with_warmup,
        set_seed,
    )

    settings = CONFIG["training"]
    set_seed(settings.get("seed", 42))
    classes = sorted(set(labels))
    label2id = {label: i for i, label in enumerate(classes)}
    tokenizer = AutoTokenizer.from_pretrained(CONFIG["pretrained_model"])
    model = AutoModelForSequenceClassification.from_pretrained(
        CONFIG["pretrained_model"], num_labels=len(classes),
        id2label=dict(enumerate(classes)), label2id=label2id,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    if settings.get("gradient_checkpointing", False):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    use_amp = device.type == "cuda" and settings.get("mixed_precision", False)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    accumulation_steps = settings.get("gradient_accumulation_steps", 1)
    if not isinstance(accumulation_steps, int) or accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be a positive integer.")
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = 0

    train_sequences = _encode_head_tail(
        tokenizer, normalize_texts(texts), settings["max_length"],
    )
    rows = list(zip(train_sequences, [label2id[label] for label in labels]))
    validation_rows = None
    if validation is not None:
        val_texts, val_labels = validation
        val_sequences = _encode_head_tail(
            tokenizer, normalize_texts(val_texts), settings["max_length"],
        )
        validation_rows = list(zip(val_sequences, [label2id[label] for label in val_labels]))

    def collate(batch):
        max_len = max(len(row[0]) for row in batch)
        input_ids, attention_mask = _pad_batch(
            [row[0] for row in batch], max_len, pad_token_id,
        )
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": torch.tensor([row[1] for row in batch], dtype=torch.long),
        }

    loader = DataLoader(rows, batch_size=settings["batch_size"], shuffle=True, collate_fn=collate)
    # Avoid CUDA foreach temporaries that can consume another model-sized buffer.
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], foreach=False)
    epochs = settings["epochs"]
    updates_per_epoch = (len(loader) + accumulation_steps - 1) // accumulation_steps
    total_updates = updates_per_epoch * epochs
    scheduler = None
    if settings.get("scheduler", "cosine") != "none":
        warmup_steps = int(total_updates * settings.get("warmup_ratio", 0.0))
        scheduler = get_cosine_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_updates,
        )
        if scheduler is not None:
            print(f"LR schedule: cosine, warmup steps: {warmup_steps}/{total_updates}", flush=True)

    class_weight_power = float(settings.get("class_weight_power", 0.0))
    class_weights = None
    if class_weight_power > 0:
        counts = torch.bincount(
            torch.tensor([row[1] for row in rows], dtype=torch.long), minlength=len(classes),
        ).float()
        weights = (len(rows) / (len(classes) * counts)) ** class_weight_power
        weights = weights / weights.mean()
        class_weights = weights.to(device)
        print("Class weights:", {classes[i]: round(float(weights[i]), 3) for i in range(len(classes))}, flush=True)
    criterion = torch.nn.CrossEntropyLoss(
        weight=class_weights, label_smoothing=float(settings.get("label_smoothing", 0.0)),
    )

    print(f"Fine-tuning {CONFIG['pretrained_model']} on {device}; {len(rows)} training rows", flush=True)
    print(f"FP16: {use_amp}; effective batch size: {settings['batch_size'] * accumulation_steps}; "
          f"maximum tokens: {settings['max_length']} (head+tail)", flush=True)
    if validation_rows is not None:
        print(f"Validation rows: {len(validation_rows)}; selection metric: "
              f"{settings.get('selection_metric', 'macro_f1')}", flush=True)
    if device.type == "cpu":
        print("CUDA is unavailable. Training will use CPU; install the GPU dependencies to use your RTX 3050.", flush=True)

    history = []
    best_score = -float("inf")
    best_epoch = None
    best_state = None
    stale_epochs = 0
    patience = int(settings.get("early_stopping_patience", 0))
    selection_metric = settings.get("selection_metric", "macro_f1")

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(loader, 1):
            # Scale the final partial accumulation group by its actual size.
            group_start = ((step - 1) // accumulation_steps) * accumulation_steps
            group_size = min(accumulation_steps, len(loader) - group_start)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                outputs = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                )
                loss = criterion(outputs.logits, batch["labels"].to(device))
            scaler.scale(loss / group_size).backward()
            if step % accumulation_steps == 0 or step == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if scheduler is not None:
                    scheduler.step()
            total_loss += loss.item()
            if step % 50 == 0:
                print(f"Epoch {epoch + 1}, batch {step}/{len(loader)}", flush=True)
        epoch_loss = total_loss / len(loader)
        if validation_rows is not None:
            metrics = _evaluate_sequences(
                model,
                [row[0] for row in validation_rows],
                [row[1] for row in validation_rows],
                settings["batch_size"], device, use_amp, pad_token_id,
            )
            history.append({"epoch": epoch + 1, "train_loss": round(epoch_loss, 4), **metrics})
            print(f"Epoch {epoch + 1}: loss={epoch_loss:.4f} val_acc={metrics['accuracy']:.4f} "
                  f"val_macro_f1={metrics['macro_f1']:.4f} val_weighted_f1={metrics['weighted_f1']:.4f}",
                  flush=True)
            score = metrics[selection_metric]
            if score > best_score + 1e-6:
                best_score = score
                best_epoch = epoch + 1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                stale_epochs = 0
            else:
                stale_epochs += 1
                if patience and stale_epochs >= patience:
                    print(f"Early stopping at epoch {epoch + 1}; best epoch: {best_epoch} "
                          f"({selection_metric}={best_score:.4f})", flush=True)
                    break
        else:
            history.append({"epoch": epoch + 1, "train_loss": round(epoch_loss, 4)})
            print(f"Epoch {epoch + 1}: loss={epoch_loss:.4f}", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    classifier = BanglaBertClassifier(model, tokenizer, settings["max_length"], settings["batch_size"])
    classifier.training_history = history
    classifier.best_epoch = best_epoch if best_epoch is not None else epochs
    classifier.best_val_macro_f1 = best_score if best_state is not None else None
    return classifier
