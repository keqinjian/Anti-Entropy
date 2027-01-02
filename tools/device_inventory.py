"""Stable physical bindings and capabilities for local planning. No CUDA calls."""


def card_identity(card):
    # Never bind to an ordinal, free memory, a driver version or a tuning result.
    return {k: card[k] for k in ("pci", "name", "sm", "sms", "vram_bytes", "uuid")
            if card.get(k) is not None}


def same_card(expected, observed):
    # A public native plan intentionally omits UUID; legacy data may omit
    # other optional fields. Comparing a fresh inventory needs stronger proof.
    return bool(expected.get("pci")) and expected["pci"] == observed.get("pci") and all(
        observed.get(k) in (None, v) for k, v in card_identity(expected).items())


def same_live_card(expected, observed):
    """A fresh probe must not silently lose an already known local UUID."""
    return same_card(expected, observed) and (not expected.get("uuid") or expected["uuid"] == observed.get("uuid"))


def locate(expected, devices):
    """No guess on missing or ambiguous devices, including shared PCI addresses."""
    matches = [d for d in devices if same_live_card(expected, d)]
    return matches[0] if len(matches) == 1 else None


def bind_grants(bindings, devices):
    """Resolve a local preset or a live allocation as an indivisible group."""
    moved = []
    for binding in bindings:
        card = locate(binding, devices)
        if (not card or binding["vram_mib"] > card["vram_bytes"] >> 20
                or any(g["gpu"] == card["gpu"] for g in moved)):
            return None
        moved.append(dict(gpu=card["gpu"], vram_mib=binding["vram_mib"]))
    return moved


def remap(grants, previous, devices):
    old = {d["gpu"]: d for d in previous}
    return bind_grants((dict(old.get(g["gpu"], {}), vram_mib=g["vram_mib"]) for g in grants), devices)


def selected(config, devices):
    by_id = {d["gpu"]: d for d in devices}
    return [by_id.get(g["gpu"], {}) for g in config["gpus"]]


def capabilities(card):
    """Only older engines need an SM fallback. A native null explicitly disables a mode."""
    if "capabilities" in card:
        return card["capabilities"]
    sm = card.get("sm") or 0
    return dict(qwen_boost=None if sm < 70 else "guarded" if sm == 70 or sm >= 80 else "staged",
                prefill_helpers=[89, 70] if sm == 89 else [sm] if sm >= 80 else [],
                flash_boost="primary" if sm >= 80 else "peer" if sm >= 70 else None)


def flash_rt_pair(cards):
    """Relative to the primary. Empty native support must override legacy guesses."""
    if len(cards) != 2:
        return None
    front, rear = cards
    peers = capabilities(front).get("flash_rt_peers")
    if peers is None:
        peers = {"auto": 89, "phase": 70} if front.get("sm") == 89 else {}
    return next((kind for kind, sm in peers.items() if sm == rear.get("sm")), None)


def staged_helpers(cards, *, phased=True):
    if len(cards) < 2:
        return False
    primary, *others = cards
    peers = capabilities(primary)["prefill_helpers"]
    if phased:
        return all(c.get("sm") in peers for c in others)
    # Ordinary strict relay supports same-architecture helpers only.
    # Very old inventory probes may omit SM; the native plan decides then.
    sm = primary.get("sm")
    known = {c["sm"] for c in others if c.get("sm")}
    if not sm and "capabilities" not in primary:
        return len(known) <= 1 and all(arch >= 80 for arch in known)
    return sm in peers and known <= {sm}
