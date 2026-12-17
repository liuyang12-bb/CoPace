"""Preserve an unchanged allocation only on the known upstream idle-swap assertion."""

import json
from hashlib import sha256

SWAP_ASSERT = "To-switch GPUs should be occupied by other jobs."


def guard(scheduler, events):
    f = scheduler._eliminate_unnecessary_suspend_resume
    get = scheduler.resource_interface.get_crs_table

    def keep_committed(prev_crs_table):
        before = get()
        try:
            return f(prev_crs_table)
        except AssertionError as exc:
            tb = exc.__traceback__
            while tb.tb_next:
                tb = tb.tb_next
            if (
                str(exc) != SWAP_ASSERT
                or tb.tb_frame.f_code is not f.__func__.__code__
                or tb.tb_lineno != 835
                or get() != before
            ):
                raise
            fields = tb.tb_frame.f_locals
            n, g = fields["_node_id"], fields["_gpu_id"]
            state = fields["crs_table"].get(n)[g]
            from macro.macro_def import IDLE_STATUS

            if state["status"] != IDLE_STATUS:
                raise
            key = scheduler.resource_interface.node_pool[n].alias
            evidence = {
                scheduler.resource_interface.node_pool[k].alias: [
                    x["used_job_id"] for x in slots.values()
                ]
                for k, slots in before.items()
            }
            events.append(
                dict(
                    timer=scheduler.global_timer,
                    job=fields["_job"].alias,
                    node=key,
                    assertion=str(exc),
                    line=tb.tb_lineno,
                    unchanged=True,
                    committed_sha256=sha256(json.dumps(evidence).encode()).hexdigest(),
                )
            )
            print("Optional swap skipped:", events[-1])
            return None

    scheduler._eliminate_unnecessary_suspend_resume = keep_committed
