"""Run the hypernetwork's frozen layers once per row, for the graph of export.fast_graph.

    ~/weightsmith/.venv/bin/python weightsmith/cache.py

Uses the model Weightsmith generates from job.json, so training sees the numbers it would
have computed itself. About 7 GB, written to ~/.weightsmith/cache.
"""

import subprocess
import sys
import tempfile

from export import HERE, T_TEXT, WEIGHTSMITH, cached_path


def main() -> None:
    import torch
    import yaml
    from safetensors.torch import save_file

    rows = {}
    with tempfile.TemporaryDirectory() as run, torch.no_grad():
        tool = WEIGHTSMITH / ".venv/bin/weightsmith"
        subprocess.run([tool, "compile", HERE / "job.json", "-o", run], check=True)
        sys.path.insert(0, run)
        # written by the tool; ruff sorts them by which files happen to be here
        import data  # noqa: I001
        import train
        from model import Model

        cfg = yaml.safe_load(train.Path(run, "config.yaml").read_text())
        with train.skip_init():
            model = Model()
        train.load_init(model, train.Path(cfg["init"]["weights"]))
        train.cast_frozen(model, torch.bfloat16)
        model.cuda().eval()
        seen = {}
        for name, module in (
            ("low", model.low[-1]),
            ("mid", model.mid[-1]),
            ("take", model.take),
        ):
            module.register_forward_hook(
                lambda _m, _i, out, name=name: seen.update({name: out})
            )
        fit, held = data.build(cfg)
        fields = fit.dataset.fields
        assert int(fields["text_mask"].sum(1).max()) <= T_TEXT
        n = len(fields["x"])
        for i in range(0, n, 48):
            batch = {k: v[i : i + 48].cuda() for k, v in fields.items()}
            b = len(batch["x"])
            with torch.autocast("cuda", torch.bfloat16):
                model(**batch)
            out = {
                "text": seen["low"][:b, :T_TEXT],
                "x": seen["mid"],
                "base": seen["take"][b:],
            }
            for k, v in out.items():
                if k not in rows:
                    rows[k] = torch.empty(n, *v.shape[1:], dtype=torch.bfloat16)
                rows[k][i : i + b] = v.bfloat16().cpu()
    rows |= {k: fields[k].contiguous() for k in ("at", "y", "keep")}
    rows["text_mask"] = fields["text_mask"][:, :T_TEXT].contiguous()
    cached_path().parent.mkdir(parents=True, exist_ok=True)
    save_file(rows, cached_path())
    print({k: list(v.shape) for k, v in rows.items()}, cached_path())


if __name__ == "__main__":
    main()
