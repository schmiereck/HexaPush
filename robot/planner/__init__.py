"""Hierarchical planner stack (SPEC v0.3 §7.2-7.4, wiki/19): E3a state -> E3b expert -> Subgoal -> E2 compass -> E1 veto -> E0.

    contracts   E3aState, CaptureState, Subgoal (the ports between the levels)
    e3b_experts task experts: SingleCanToGoal (expert 1), PushToPoint (expert 2); read only E3aState + CaptureState + task
    e2_compass  task-free: Subgoal -> one action of actions_v1 (0..6, 9..12)
    e1_veto     task-free: blocks leg / sweep / pusher-corridor contacts against the E3a can map, offers a safe action
    stack       PlannerStack: PoseFilter (E3a baseline) + expert + E2 + E1, one call per step
Nothing here reads pixels or ground truth; E0 (safety shield) stays with the caller.
"""
