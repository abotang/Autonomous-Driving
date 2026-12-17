"""Run a complete rule episode with all four module boundaries serialized.

Usage: python -m drive.loopback. No ROS, AirSim, GPU or ML libraries required.
"""
from .control import control
from .decision import rule_decision
from .interfaces import COMMAND_TOPIC, DECISION_TOPIC, OBSERVATION_TOPIC, PLAN_TOPIC
from .perception import capture
from .planning import plan
from .ros2_adapter import decode, encode
from .task import Bicycle, Episode


def transfer(topic, message):
    """In a future ROS node, publish the text and decode it in the subscriber."""
    return decode(topic, encode(topic, message))


def run(seed=10000, log=print):
    sim = Bicycle()
    try:
        ep = Episode(sim, "fast", "challenge", seed)
        previous = None
        while True:
            frame = transfer(OBSERVATION_TOPIC, capture(ep, "state"))
            intent = transfer(DECISION_TOPIC, rule_decision(frame))
            path = transfer(PLAN_TOPIC, plan(frame, intent))
            cmd = transfer(COMMAND_TOPIC, control(frame, path))
            if intent.intent != previous:
                log(f"step {ep.n:3}   x={ep.s.x:5.1f} m   {intent.intent:>5}   "
                    f"target_y={path.path[-1][1]:5.2f} m   "
                    f"action=({cmd.action[0]:+.3f}, {cmd.action[1]:+.3f})")
                previous = intent.intent
            _, done, truncated, stats = ep.apply(cmd)
            if done or truncated:
                log(f"steps={ep.n}  success={stats['success']}  collision={stats['collision']}")
                return stats
    finally:
        sim.close()


if __name__ == "__main__":
    run()
