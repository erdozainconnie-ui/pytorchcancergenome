"""Zero-shot variant effect scoring with ESM-2 (masked-marginal method).

For a variant wt -> mut at 1-indexed position p, we mask position p, run one
forward pass, and take:

    score = log P(mut | masked context) - log P(wt | masked context)

Large negative scores mean the model is surprised by the substitution, which
usually indicates a constrained position. No training involved.

Reference: Meier et al., "Language models enable zero-shot prediction of the
effects of mutations on protein function" (2021).
"""

from __future__ import annotations

from collections import defaultdict

import torch

# NOTE: `esm` is imported lazily inside ESMScorer so that the pure helpers in
# this module (notably `window`) can be imported and unit-tested without the
# fair-esm dependency or a model download.

# Rough context limits. ESM-2 was trained at 1024 tokens; we leave room for the
# BOS/EOS tokens. Longer proteins get a window centred on the mutated residue.
MAX_LEN = 1022


def pick_device(preference: str = "auto") -> torch.device:
    """Choose cuda > mps > cpu, unless the caller forces one."""
    if preference != "auto":
        return torch.device(preference)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def window(seq: str, pos: int, max_len: int = MAX_LEN) -> tuple[str, int]:
    """Crop a long sequence to max_len residues centred on `pos` (1-indexed).

    Returns (subsequence, new_1indexed_position).

    Proteins like APC (2843 aa) and EGFR (1210 aa) exceed the context limit, so
    this is not an edge case - it fires on real genes in the spike set. Document
    in your README that long proteins are scored in local context only; it is a
    genuine limitation of the method, not a bug.
    """
    n = len(seq)
    if n <= max_len:
        return seq, pos
    half = max_len // 2
    start = max(0, pos - 1 - half)
    end = min(n, start + max_len)
    start = max(0, end - max_len)
    return seq[start:end], pos - start


class ESMScorer:
    """Thin wrapper over an ESM-2 model for masked-marginal variant scoring."""

    def __init__(
        self,
        model_name: str = "esm2_t33_650M_UR50D",
        device: str = "auto",
        max_len: int = MAX_LEN,
    ) -> None:
        try:
            import esm
        except ImportError as err:  # pragma: no cover
            raise ImportError("fair-esm is not installed. Run: pip install fair-esm") from err

        print(f"Loading {model_name} (first run downloads weights to ~/.cache/torch) ...")
        loader = getattr(esm.pretrained, model_name)
        self.model, self.alphabet = loader()
        self.batch_converter = self.alphabet.get_batch_converter()
        self.device = pick_device(device)
        self.model = self.model.to(self.device).eval()
        self.max_len = max_len
        print(f"  model ready on {self.device}")

    @torch.no_grad()
    def _masked_logprobs(self, seq: str, pos: int) -> torch.Tensor:
        """Log-softmax over the vocabulary at `pos` with that position masked."""
        sub, p = window(seq, pos, self.max_len)
        _, _, tokens = self.batch_converter([("protein", sub)])
        tokens = tokens.to(self.device)
        # BOS occupies index 0, so 1-indexed residue p sits at token index p.
        tokens[0, p] = self.alphabet.mask_idx
        logits = self.model(tokens)["logits"]
        return torch.log_softmax(logits[0, p].float(), dim=-1).cpu()

    def score(self, variants: list[dict], sequences: dict[str, str]) -> list[float]:
        """Score a list of variant dicts (uniprot, position, wt_aa, mut_aa).

        Variants sharing a (protein, position) pair reuse a single forward pass,
        which matters once you have thousands of mutations at TP53 hotspots.
        """
        groups: dict[tuple[str, int], list[int]] = defaultdict(list)
        for i, v in enumerate(variants):
            groups[(v["uniprot"], int(v["position"]))].append(i)

        scores = [float("nan")] * len(variants)
        for n, ((acc, pos), idxs) in enumerate(groups.items(), start=1):
            if n % 10 == 0 or n == 1:
                print(f"  scoring position {n}/{len(groups)} ...", flush=True)
            logprobs = self._masked_logprobs(sequences[acc], pos)
            for i in idxs:
                wt_idx = self.alphabet.get_idx(variants[i]["wt_aa"])
                mut_idx = self.alphabet.get_idx(variants[i]["mut_aa"])
                scores[i] = float(logprobs[mut_idx] - logprobs[wt_idx])
        return scores
