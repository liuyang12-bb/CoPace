"""Reader policies and independent verification of the rank-level training records."""
from .common import check as require

BATCH, STEPS, MICRO, SEED = 32, 2, 4, 481904
ROUTES = {
    "ddp_sampler": ("xy", "xy"),
    "pp_label_metadata": ("x", "y"),
    "pp_forward_label": ("xy", ""),
    "pp_two_loaders": ("xy", "xy"),
    "tp_leader": ("xy", ""),
    "tp_two_loaders": ("xy", "xy"),
}


def verify(plans, reports, target, events):
    require(len(reports) == len(plans)*2*STEPS, "unexpected activity")
    by = {(x["route"], x["rank"], x["step"]): x for x in reports}
    require(len(by) == len(reports) and len({r["pid"] for r in reports}) == 2, "rank count")
    table = []
    for name in plans:
        counts = [0, 0]
        labels = [0, 0]
        max_grad = max_param = max_loss = 0.
        for step, goal in enumerate(target):
            seen_grad, seen_state = set(), set()
            batch = events[step*BATCH:(step+1)*BATCH]
            ranks = [by[name, rank, step] for rank in (0, 1)]
            require(ranks[0]["broadcast_from_rank0"] == ranks[1]["broadcast_from_rank0"],
                    "broadcast payload difference")
            fields_sent = {"pp_forward_label":"y", "tp_leader":"xy"}.get(name,"")
            require("".join(x["field"] for x in ranks[0]["broadcast_from_rank0"]) == fields_sent,
                    "broadcast field mismatch")
            for rank, row in enumerate(ranks):
                observed = row["read"]
                fields = ROUTES[name][rank]
                expected = batch[rank::2] if name == "ddp_sampler" else batch if fields else []
                require(len(expected) == len(observed), "bad reader count")
                for actual, original in zip(observed, expected, strict=True):
                    cols = {"id"} | ({"jpeg_bytes", "image_sha256"} if "x" in fields else set())
                    if "y" in fields:
                        cols.add("label")
                    require(actual == {k: original[k] for k in cols}, "ID/field/content mismatch")
                    counts[rank] += int("image_sha256" in actual)
                    labels[rank] += int("label" in actual)
                seen_grad.update(row["max_gradient_difference"])
                seen_state.update(row["max_parameter_difference"])
                max_grad = max(max_grad, *row["max_gradient_difference"].values())
                max_param = max(max_param, *row["max_parameter_difference"].values())
                max_loss = max(max_loss, abs(row["loss"] - goal["loss"]))
            require(seen_grad == set(goal["gradients"]) and seen_state == set(goal["state"]),
                    "parameter coverage")
        require(max_loss < 2e-6 and max_grad < 1e-5 and max_param < 1e-5, "absolute error")
        table.append(dict(route=name, images=counts, labels=labels, effective=BATCH*STEPS,
                          total_jpeg_decodes=sum(counts), max_gradient_abs=max_grad,
                          max_parameter_abs=max_param, max_loss_abs=max_loss))
    return table
