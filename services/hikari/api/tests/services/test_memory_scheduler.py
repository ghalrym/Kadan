import unittest

from api.services.memory_scheduler import (
    GIB,
    Action,
    MachineLedger,
    Requirement,
    WorkerSlot,
    plan_growth,
    plan_load,
)


def ledger(ram=64, vram=(24,)):
    return MachineLedger.from_machine(
        {
            "ram_total": 2 * ram * GIB,
            "ram_free": ram * GIB,
            "devices": [
                {"vram_total": 2 * v * GIB, "vram_free": v * GIB} for v in vram
            ],
        },
        ["llm", "tts", "speech", "image"],
    )


def requirement(host_min, device_min, host_pref=None, device_pref=None):
    return Requirement(
        model="m",
        minimum=(host_min * GIB, device_min * GIB),
        preferred=(
            (host_pref if host_pref is not None else host_min) * GIB,
            (device_pref if device_pref is not None else device_min) * GIB,
        ),
    )


def load(machine, name, budget, *, pending=0, busy=False, used=0.0, need=None):
    slot = machine.workers[name]
    slot.loaded, slot.busy, slot.pending, slot.last_used = True, busy, pending, used
    slot.budget = [value * GIB for value in budget]
    slot.requirement = need


class CapacityTests(unittest.TestCase):
    def test_host_only_worker_obeys_container_limit(self):
        machine = ledger(ram=64, vram=(24,))
        slot = WorkerSlot(
            name="cpu_worker",
            kind="speech",
            devices=[],
            budget=[0, 0],
            requirement=requirement(15, 0),
        )
        machine.workers["cpu_worker"] = slot
        self.assertEqual(
            plan_load(machine, "cpu_worker"),
            [Action("load", "cpu_worker", [15 * GIB, 0])],
        )
        slot.host_limit = 14 * GIB
        self.assertIsNone(plan_load(machine, "cpu_worker"))

    def test_container_cap_limits_initial_grant_and_idle_growth(self):
        machine = ledger(ram=400)
        slot = machine.workers["llm"]
        slot.host_limit = 23 * GIB
        slot.requirement = requirement(16, 1, 100, 1)
        actions = plan_load(machine, "llm")
        self.assertEqual(actions[0].budget, [23 * GIB, GIB])
        machine.apply(actions[0])
        self.assertEqual(plan_growth(machine), [])

    def test_growth_that_keeps_existing_gpu_placement_still_respects_container_cap(
        self,
    ):
        machine = ledger(ram=400, vram=(4, 24))
        load(machine, "llm", [16, 4, 0], need=requirement(8, 4, 100, 10))
        machine.workers["llm"].host_limit = 23 * GIB
        self.assertEqual(
            plan_growth(machine), [Action("load", "llm", [23 * GIB, 4 * GIB, 0])]
        )

    def test_container_cap_above_physical_free_does_not_inflate_grant(self):
        machine = ledger(ram=20)
        machine.workers["image"].host_limit = 400 * GIB
        machine.workers["image"].requirement = requirement(10, 0, 100, 0)
        self.assertEqual(plan_load(machine, "image")[0].budget, [20 * GIB, 0])

    def test_capped_minimum_does_not_reserve_unusable_language_ram(self):
        machine = ledger(ram=40)
        machine.workers["llm"].host_limit = 23 * GIB
        machine.workers["llm"].requirement = requirement(24, 0)
        machine.workers["image"].requirement = requirement(30, 0)
        self.assertIsNone(plan_load(machine, "llm"))
        self.assertEqual(plan_load(machine, "image")[0].budget, [30 * GIB, 0])

    def test_combined_grants_stay_within_physical_ram(self):
        machine = ledger(ram=40)
        language = machine.workers["llm"]
        language.host_limit = 23 * GIB
        language.requirement = requirement(16, 0, 100, 0)
        machine.apply(plan_load(machine, "llm")[0])
        language.busy = True
        picture = machine.workers["image"]
        picture.host_limit = 30 * GIB
        picture.requirement = requirement(18, 0)
        self.assertIsNone(plan_load(machine, "image"))
        picture.requirement = requirement(10, 0, 30, 0)
        machine.apply(plan_load(machine, "image")[0])
        self.assertEqual(machine.free()[0], 0)
        self.assertEqual(language.budget[0], 23 * GIB)
        self.assertEqual(picture.budget[0], 17 * GIB)

    def test_capacity_is_free_memory_at_connection_not_totals(self):
        machine = ledger(ram=64, vram=(24, 12))
        self.assertEqual(machine.capacity, [64 * GIB, 24 * GIB, 12 * GIB])
        self.assertNotIn("store", machine.workers)

    def test_budget_is_capped_at_preferred_and_placed_on_the_roomiest_device(self):
        machine = ledger(vram=(8, 20))
        machine.workers["image"].requirement = requirement(2, 6, 4, 10)
        self.assertEqual(
            plan_load(machine, "image"),
            [Action("load", "image", [4 * GIB, 0, 10 * GIB])],
        )

    def test_flexible_language_model_takes_what_is_free_above_its_minimum(self):
        machine = ledger(ram=64, vram=(24,))
        load(machine, "image", [4, 14])
        machine.workers["llm"].requirement = requirement(10, 6, 60, 40)
        self.assertEqual(
            plan_load(machine, "llm"),
            [Action("load", "llm", [60 * GIB, 10 * GIB])],
        )

    def test_host_only_worker_needs_no_device(self):
        machine = ledger(vram=(1,))
        load(machine, "image", [0, 1])
        machine.workers["speech"].requirement = requirement(4, 0)
        self.assertEqual(
            plan_load(machine, "speech"),
            [Action("load", "speech", [4 * GIB, 0])],
        )

    def test_unknown_requirement_waits(self):
        self.assertIsNone(plan_load(ledger(), "image"))


class DisplacementTests(unittest.TestCase):
    def test_lowest_priority_then_least_recent_idle_worker_is_offloaded_first(self):
        machine = ledger(vram=(24,))
        load(machine, "speech", [4, 8], used=1.0)
        load(machine, "image", [4, 8], used=5.0)
        load(machine, "tts", [4, 8], used=0.0)
        machine.workers["llm"].requirement = requirement(1, 8)
        self.assertEqual(
            plan_load(machine, "llm"),
            [Action("offload", "image"), Action("load", "llm", [GIB, 8 * GIB])],
        )

    def test_language_model_shrinks_before_it_is_offloaded(self):
        machine = ledger(vram=(24,))
        load(machine, "llm", [40, 24], need=requirement(10, 6, 60, 40))
        machine.workers["image"].requirement = requirement(4, 14)
        # Only VRAM is short, so the language model keeps its RAM.
        self.assertEqual(
            plan_load(machine, "image"),
            [
                Action("load", "llm", [40 * GIB, 6 * GIB]),
                Action("load", "image", [4 * GIB, 14 * GIB]),
            ],
        )

    def test_ram_only_shortage_shrinks_only_ram(self):
        machine = ledger(ram=48, vram=(24,))
        load(machine, "llm", [40, 6], need=requirement(10, 6, 60, 40))
        machine.workers["image"].requirement = requirement(16, 4)
        self.assertEqual(
            plan_load(machine, "image"),
            [
                Action("load", "llm", [10 * GIB, 6 * GIB]),
                Action("load", "image", [16 * GIB, 4 * GIB]),
            ],
        )

    def test_shrinking_that_is_not_enough_becomes_an_offload(self):
        machine = ledger(vram=(24,))
        load(machine, "llm", [40, 24], need=requirement(10, 12, 60, 40))
        machine.workers["image"].requirement = requirement(4, 20)
        self.assertEqual(
            plan_load(machine, "image"),
            [Action("offload", "llm"), Action("load", "image", [4 * GIB, 20 * GIB])],
        )

    def test_busy_workers_are_never_displaced(self):
        machine = ledger(vram=(24,))
        load(machine, "image", [4, 24], busy=True)
        machine.workers["llm"].requirement = requirement(4, 8)
        self.assertIsNone(plan_load(machine, "llm"))

    def test_queued_work_is_displaced_only_by_higher_priority(self):
        machine = ledger(vram=(24,))
        load(machine, "speech", [4, 24], pending=2)
        machine.workers["image"].requirement = requirement(4, 8)
        self.assertIsNone(plan_load(machine, "image"))
        machine.workers["tts"].requirement = requirement(4, 8)
        self.assertEqual(
            plan_load(machine, "tts"),
            [Action("offload", "speech"), Action("load", "tts", [4 * GIB, 8 * GIB])],
        )

    def test_queued_language_model_keeps_memory_against_lower_priority(self):
        machine = ledger(vram=(24,))
        load(machine, "llm", [40, 24], pending=1, need=requirement(10, 6, 60, 40))
        machine.workers["image"].requirement = requirement(4, 14)
        self.assertIsNone(plan_load(machine, "image"))

    def test_several_offloads_combine_until_the_worker_fits(self):
        machine = ledger(vram=(24,))
        load(machine, "speech", [2, 10], used=1.0)
        load(machine, "image", [2, 10], used=2.0)
        machine.workers["llm"].requirement = requirement(4, 20)
        self.assertEqual(
            plan_load(machine, "llm"),
            [
                Action("offload", "image"),
                Action("offload", "speech"),
                Action("load", "llm", [4 * GIB, 20 * GIB]),
            ],
        )


class GrowthTests(unittest.TestCase):
    def test_idle_flexible_worker_grows_into_free_memory(self):
        machine = ledger(ram=64, vram=(24,))
        load(machine, "llm", [10, 6], need=requirement(10, 6, 60, 40))
        self.assertEqual(
            plan_growth(machine), [Action("load", "llm", [60 * GIB, 24 * GIB])]
        )
        # Planning never changes the ledger; the hub applies accepted actions.
        self.assertEqual(machine.workers["llm"].budget, [10 * GIB, 6 * GIB])

    def test_no_growth_while_another_worker_waits_or_below_threshold(self):
        machine = ledger(ram=64, vram=(24,))
        load(machine, "llm", [10, 6], need=requirement(10, 6, 60, 40))
        machine.workers["image"].pending = 1
        self.assertEqual(plan_growth(machine), [])
        machine.workers["image"].pending = 0
        load(machine, "llm", [60, 23.5], need=requirement(10, 6, 60, 40))
        self.assertEqual(plan_growth(machine), [])

    def test_busy_worker_does_not_grow(self):
        machine = ledger()
        load(machine, "llm", [10, 6], busy=True, need=requirement(10, 6, 60, 40))
        self.assertEqual(plan_growth(machine), [])


class LanguagePriorityTests(unittest.TestCase):
    def test_other_workers_leave_room_for_the_language_model(self):
        machine = ledger(ram=64, vram=(24,))
        machine.workers["llm"].requirement = requirement(10, 6, 30, 22)
        machine.workers["image"].requirement = requirement(16, 2, 40, 33)
        self.assertEqual(
            plan_load(machine, "image"),
            [Action("load", "image", [40 * GIB, 18 * GIB])],
        )

    def test_growth_keeps_the_language_reserve(self):
        machine = ledger(ram=64, vram=(24,))
        machine.workers["llm"].requirement = requirement(10, 6, 30, 22)
        load(machine, "image", [40, 18], need=requirement(16, 2, 40, 33))
        self.assertEqual(plan_growth(machine), [])

    def test_only_the_language_tier_is_reserved(self):
        machine = ledger(ram=64, vram=(24,))
        machine.workers["tts"].requirement = requirement(2, 6)
        machine.workers["image"].requirement = requirement(4, 3, 40, 33)
        self.assertEqual(
            plan_load(machine, "image"),
            [Action("load", "image", [40 * GIB, 24 * GIB])],
        )

    def test_worker_still_runs_when_the_reserve_does_not_leave_room(self):
        machine = ledger(ram=64, vram=(8,))
        machine.workers["llm"].requirement = requirement(10, 6, 30, 22)
        machine.workers["image"].requirement = requirement(16, 4, 40, 33)
        self.assertEqual(
            plan_load(machine, "image"),
            [Action("load", "image", [40 * GIB, 8 * GIB])],
        )

    def test_language_model_reclaims_only_the_vram_it_lacks_from_an_idle_image(self):
        machine = ledger(ram=60, vram=(24,))
        load(machine, "llm", [30, 6], need=requirement(10, 6, 30, 22))
        load(machine, "image", [30, 18], need=requirement(16, 2, 40, 33))
        self.assertEqual(
            plan_growth(machine),
            [
                Action("load", "image", [30 * GIB, 2 * GIB]),
                Action("load", "llm", [30 * GIB, 22 * GIB]),
            ],
        )

    def test_busy_or_queued_workers_are_not_reclaimed(self):
        for state in ({"busy": True}, {"pending": 1}):
            with self.subTest(state=state):
                machine = ledger(ram=60, vram=(24,))
                load(machine, "llm", [30, 6], need=requirement(10, 6, 30, 22))
                load(
                    machine, "image", [30, 18], need=requirement(16, 2, 40, 33), **state
                )
                self.assertEqual(plan_growth(machine), [])


def spread(host_min, device_min, host_pref, device_pref, floor):
    need = requirement(host_min, device_min, host_pref, device_pref)
    need.device_floor = floor * GIB
    return need


class MultiGpuTests(unittest.TestCase):
    def test_lone_workload_spreads_across_both_gpus(self):
        machine = ledger(ram=64, vram=(24, 24))
        machine.workers["llm"].requirement = spread(10, 6, 30, 40, 2)
        # 40 GiB preferred on one GPU, plus one extra floor for the second.
        self.assertEqual(
            plan_load(machine, "llm"),
            [Action("load", "llm", [30 * GIB, 24 * GIB, 18 * GIB])],
        )

    def test_minimum_may_be_split_when_no_single_gpu_holds_it(self):
        machine = ledger(ram=64, vram=(8, 8))
        machine.workers["llm"].requirement = spread(10, 12, 30, 40, 2)
        budget = plan_load(machine, "llm")[0].budget
        self.assertEqual(budget, [30 * GIB, 8 * GIB, 8 * GIB])

    def test_every_gpu_used_needs_its_own_floor(self):
        machine = ledger(ram=64, vram=(10, 1))
        machine.workers["llm"].requirement = spread(10, 10, 30, 40, 2)
        self.assertEqual(
            plan_load(machine, "llm"),
            [Action("load", "llm", [30 * GIB, 10 * GIB, 0])],
        )

    def test_competing_single_gpu_workers_take_separate_gpus(self):
        machine = ledger(ram=64, vram=(24, 24))
        load(machine, "llm", [10, 24, 0], need=spread(10, 6, 10, 20, 2))
        machine.workers["image"].requirement = spread(4, 2, 4, 20, 2)
        self.assertEqual(
            plan_load(machine, "image"),
            [Action("load", "image", [4 * GIB, 0, 20 * GIB])],
        )

    def test_shrink_keeps_a_floor_on_every_gpu_it_uses(self):
        machine = ledger(ram=64, vram=(24, 24))
        load(machine, "llm", [30, 24, 18], need=spread(10, 6, 30, 40, 2))
        machine.workers["image"].requirement = spread(4, 20, 4, 20, 3)
        actions = plan_load(machine, "image")
        self.assertEqual(
            actions[0], Action("load", "llm", [30 * GIB, 6 * GIB, 2 * GIB])
        )
        self.assertEqual(actions[1].worker, "image")

    def test_growth_can_add_a_gpu(self):
        machine = ledger(ram=64, vram=(24, 24))
        load(machine, "llm", [30, 24, 0], need=spread(10, 6, 30, 40, 2))
        self.assertEqual(
            plan_growth(machine),
            [Action("load", "llm", [30 * GIB, 24 * GIB, 18 * GIB])],
        )

    def test_growth_never_exceeds_the_preference_across_gpus(self):
        # A roomier second GPU must not add a copy beside the current share.
        machine = ledger(ram=64, vram=(21, 24))
        load(machine, "llm", [30, 20, 0], need=spread(10, 6, 30, 20, 2))
        self.assertEqual(plan_growth(machine), [])

    def test_growth_in_place_stays_within_the_spread_preference(self):
        machine = ledger(ram=64, vram=(24, 24))
        load(machine, "llm", [30, 10, 10], need=spread(10, 6, 30, 20, 2))
        machine.workers["image"].loaded = True
        machine.workers["image"].budget = [0, 0, 4 * GIB]
        grown = plan_growth(machine)[0].budget
        self.assertLessEqual(sum(grown[1:]), 22 * GIB)

    def test_growth_donor_cooldown_prevents_immediate_eviction_thrash(self):
        machine = ledger(ram=64, vram=(24,))
        load(machine, "llm", [30, 16], need=requirement(10, 10, 30, 22))
        load(machine, "tts", [8, 8], need=requirement(2, 2, 8, 8))
        machine.workers["tts"].last_used = 100.0
        # Recently-used warm donor is protected during cooldown window (#619).
        self.assertEqual(
            plan_growth(machine, now=105.0, donor_cooldown_seconds=30.0), []
        )
        # Once idle past cooldown, idle growth reclaims donor headroom cleanly.
        actions = plan_growth(machine, now=135.0, donor_cooldown_seconds=30.0)
        self.assertEqual(
            actions,
            [
                Action("load", "tts", [8 * GIB, 2 * GIB]),
                Action("load", "llm", [30 * GIB, 22 * GIB]),
            ],
        )

    def test_language_reserve_spans_gpus_like_a_real_grant(self):
        machine = ledger(ram=64, vram=(24, 24))
        machine.workers["llm"].requirement = spread(10, 30, 10, 30, 2)
        machine.workers["image"].requirement = spread(4, 2, 4, 40, 2)
        # Language would start as [24, 8], so the image gets the other 16.
        self.assertEqual(
            plan_load(machine, "image"),
            [Action("load", "image", [4 * GIB, 0, 16 * GIB])],
        )


class RamCachePressureTests(unittest.TestCase):
    def test_unloaded_ram_cache_can_be_reclaimed_to_admit_work(self):
        machine = ledger(ram=8)
        cache = machine.workers["llm"]
        cache.budget = [4 * GIB, 0]
        machine.workers["image"].requirement = requirement(6, 8)
        self.assertEqual(
            plan_load(machine, "image"),
            [Action("offload", "llm"), Action("load", "image", [6 * GIB, 8 * GIB])],
        )

    def test_restoring_worker_reuses_its_own_ram_budget(self):
        machine = ledger(ram=8)
        cache = machine.workers["llm"]
        cache.budget = [4 * GIB, 0]
        cache.requirement = requirement(6, 8)
        self.assertEqual(
            plan_load(machine, "llm"), [Action("load", "llm", [6 * GIB, 8 * GIB])]
        )

    def test_busy_or_queued_cache_is_not_reclaimed_by_lower_priority(self):
        for attr in ("busy", "pending", "releasing"):
            with self.subTest(attr=attr):
                machine = ledger(ram=8)
                cache = machine.workers["llm"]
                cache.budget = [4 * GIB, 0]
                setattr(cache, attr, 1)
                machine.workers["image"].requirement = requirement(6, 8)
                self.assertIsNone(plan_load(machine, "image"))


class UnifiedMemoryTests(unittest.TestCase):
    def _unified(self, ram=24, gpu=18):
        return MachineLedger.from_machine(
            {
                "ram_total": ram * GIB,
                "ram_free": ram * GIB,
                "unified_memory": True,
                "devices": [{"vram_total": gpu * GIB, "vram_free": gpu * GIB}],
            },
            ["llm", "tts", "speech", "image"],
        )

    def test_host_and_gpu_share_physical_pool_without_double_counting(self):
        machine = self._unified(ram=24, gpu=18)
        # Asking for 10 GiB host + 16 GiB GPU = 26 GiB > 24 GiB total must fail.
        machine.workers["llm"].requirement = requirement(10, 16)
        self.assertIsNone(plan_load(machine, "llm"))

        # Asking for 6 GiB host + 16 GiB GPU (pref 20 host, 18 gpu) fits within 24 GiB.
        machine.workers["llm"].requirement = requirement(6, 16, 20, 18)
        actions = plan_load(machine, "llm")
        self.assertEqual(actions, [Action("load", "llm", [6 * GIB, 18 * GIB])])
        machine.apply(actions[0])
        self.assertEqual(machine.free(), [0, 0])

    def test_offloads_idle_worker_to_reclaim_shared_pool(self):
        machine = self._unified(ram=24, gpu=18)
        load(machine, "image", [4, 12], need=requirement(4, 10, 8, 14))
        self.assertEqual(machine.free(), [8 * GIB, 6 * GIB])
        # LLM needs 4 host + 10 GPU = 14 GiB; shrinking image saves only 2 GiB,
        # so image must be offloaded to free 16 GiB.
        machine.workers["llm"].requirement = requirement(4, 10, 8, 16)
        actions = plan_load(machine, "llm")
        self.assertEqual(
            actions,
            [
                Action("offload", "image"),
                Action("load", "llm", [8 * GIB, 16 * GIB]),
            ],
        )

    def test_loaded_unified_worker_does_not_retrigger_needs_grant(self):
        from api.services.memory_scheduler import needs_grant

        machine = self._unified(ram=24, gpu=18)
        load(machine, "llm", [6, 16], pending=1, need=requirement(6, 16, 10, 18))
        self.assertFalse(needs_grant(machine, machine.workers["llm"]))

    def test_unified_growth_stays_within_shared_pool(self):
        machine = self._unified(ram=24, gpu=18)
        load(machine, "llm", [4, 10], need=requirement(4, 10, 10, 18))
        actions = plan_growth(machine)
        self.assertEqual(actions, [Action("load", "llm", [6 * GIB, 18 * GIB])])
        machine.apply(actions[0])
        self.assertEqual(sum(machine.workers["llm"].budget), 24 * GIB)
        self.assertEqual(machine.free(), [0, 0])
