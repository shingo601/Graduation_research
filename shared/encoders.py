"""Frozen code embeddings for the single-model and ensemble experiments."""

MAX_LENGTH = 256

# The original ensemble, its caches and its metrics assume these three models.
BASELINE_ENCODERS = {
    "MiniLM": ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"),
    "CodeBERT": ("microsoft/codebert-base", "3b0952feddeffad0063f274080e3c23d75e7eb39"),
    "GraphCodeBERT": ("microsoft/graphcodebert-base", "2b0488a7bb0eefc7041f1bb2cad1ab26b0da269d"),
}

ENCODERS = {
    **BASELINE_ENCODERS,
    "UniXcoder": ("microsoft/unixcoder-base", "5604afdc964f6c53782a6813140ade5216b99006"),
    "CodeT5-small": ("Salesforce/codet5-small", "b1ee9570c289f21b5922b9c768a1ce12957bf968"),
    "CodeT5+220M": ("Salesforce/codet5p-220m", "2b92f36e2782341a50551759fdba0dd15e821f99"),
    "CodeT5+770M": ("Salesforce/codet5p-770m", "3f7cc6e80aee6612f41253b5ee28f09f86faa35f"),
    "CodeReviewer": ("microsoft/codereviewer", "094aaac6bdf47cc1eb5b3ab393dae76e7ba3b423"),
    "PLBART": ("uclanlp/plbart-base", "cf5287241fcff3819f6ade49635dc2d77efee032"),
}


def load_encoder(name):
    from transformers import AutoConfig, AutoModel, AutoTokenizer, T5EncoderModel

    model_id, revision = ENCODERS[name]
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    config = AutoConfig.from_pretrained(model_id, revision=revision)
    # T5 can load just the encoder. For PLBART discard the decoder before
    # moving the model to the GPU. Neither path requires decoder input IDs.
    model_class = T5EncoderModel if config.model_type == "t5" else AutoModel
    model = model_class.from_pretrained(
        model_id, config=config, revision=revision, use_safetensors=(name == "MiniLM")
    )
    if config.is_encoder_decoder and config.model_type != "t5":
        model = model.get_encoder()
    return tokenizer, model.requires_grad_(False).eval()


def tokenize(name, tokenizer, texts, max_length):
    if name == "MiniLM":
        # Match SentenceTransformer's whitespace handling in the original RQ1.
        texts = [text.strip() for text in texts]
    if name == "UniXcoder":
        # Microsoft UniXcoder encoder-only format: <s> <encoder-only> </s> code </s>.
        prefix = [tokenizer.cls_token_id, tokenizer.convert_tokens_to_ids("<encoder-only>"),
                  tokenizer.sep_token_id]
        code = tokenizer(texts, add_special_tokens=False, truncation=True, max_length=max_length - 4)
        ids = [prefix + row + [tokenizer.sep_token_id] for row in code["input_ids"]]
        return tokenizer.pad({"input_ids": ids}, padding=True, return_tensors="pt")
    return tokenizer(
        texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
    )


def encode(name, texts, device, batch_size, *, max_length=MAX_LENGTH):
    import numpy as np
    import torch

    tokenizer, model = load_encoder(name)
    model.to(device)
    parts = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            tokens = tokenize(name, tokenizer, batch, max_length).to(device)
            hidden = model(**tokens).last_hidden_state
            mask = tokens["attention_mask"].unsqueeze(-1)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
            parts.append(torch.nn.functional.normalize(pooled, dim=1).cpu().numpy())
            done = min(start + batch_size, len(texts))
            if (start // batch_size + 1) % 50 == 0 or done == len(texts):
                print(f"  Encoded {done:,}/{len(texts):,} PRs", flush=True)
    return np.concatenate(parts)
