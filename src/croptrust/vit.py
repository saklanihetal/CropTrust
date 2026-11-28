MODEL_NAME = "vit_small_patch16_224.augreg_in21k_ft_in1k"

class PretrainedViTUnavailable(RuntimeError):
    pass

def build_vit_small(num_classes=34, pretrained=True):
    try:
        import timm
        model = timm.create_model(
            MODEL_NAME,
            pretrained=pretrained,
            num_classes=num_classes
        )
    except Exception as e:
        raise PretrainedViTUnavailable(
            f"Could not load pretrained ViT-Small: {e}"
        ) from e

    if pretrained:
        cfg = getattr(model, "pretrained_cfg", {}) or {}
        if not (cfg.get("url") or cfg.get("hf_hub_id")):
            raise PretrainedViTUnavailable(
                "No pretrained checkpoint source found."
            )

    return model
