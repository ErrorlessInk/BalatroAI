"""Decision-time planning on top of a frozen policy (research code; training never imports it).

``worlds``  imagined worlds re-drawn from public information, and policy rollouts in them
``ledger``  the offline study: what each cheap estimate of a candidate is worth against long rollouts
``planner`` the search itself
"""
