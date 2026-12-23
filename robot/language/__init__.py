"""Robot language: fixed-slot commands and reports above the planner (ProveNet wiki/20, wiki/roboter_sprache_konzept.md).

    grammar    text <-> slots, form check, vocabulary (no geometry)
    vectors    slots <-> 40 x n matrix (later network input)
    geometry   table places and the one definition of every relation (filter, target and report share it)
    world      WorldState the resolver reads; world_from_e3a() adapts E3aState + CaptureState
    resolver   command + world -> Order (order_v1), resolved once on arrival; check() -> is the order fulfilled?
    describe   world -> statements, answers to questions, candidate reports

Standard library only, so it also runs on the robot. Nothing here moves the robot or imports planner code.
"""
