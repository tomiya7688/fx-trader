from pathlib import Path

from fx_trader.freshness import Status as Freshness
from fx_trader.services import control
from fx_trader.services.registry import Service, load_registry

LEADLAG = Service(
    name="leadlag",
    title="先行遅行",
    args=("record-leadlag",),
    freshness=("leadlag-lead", "leadlag-follow"),
    quiet_with=(("leadlag-follow", "price", "gmo_crypto"),),
)
PROCS = [{"ProcessId": 3, "CommandLine": '"C:/x/python.exe" -m fx_trader record-leadlag'}]


def _fresh(lead_age=1, follow_age=1000, peer_age=1000):
    peer = {} if peer_age is None else {("gmo_crypto",): peer_age, ("bitflyer",): 1}
    return [
        Freshness("price", 1, peer, False),
        Freshness("leadlag-lead", lead_age, {}, lead_age > 300),
        Freshness("leadlag-follow", follow_age, {}, follow_age > 300),
    ]


def _state(fresh):
    return control.status([LEADLAG], PROCS, fresh)[0].state


def test_follow_stall_with_quiet_peer_is_venue_stop_and_is_not_restarted():
    killed, started = [], []
    done = control.watch_once([LEADLAG], PROCS, _fresh(), killed.append, started.append)
    assert _state(_fresh()) == "先方停止"
    assert (done, killed, started) == ([], [], [])


def test_follow_stall_while_peer_receives_is_a_hang():
    assert _state(_fresh(peer_age=2)) == "固まり"


def test_lead_stall_is_a_hang_even_when_peer_is_quiet():
    assert _state(_fresh(lead_age=1000)) == "固まり"


def test_unknown_peer_is_a_hang():
    assert _state(_fresh(peer_age=None)) == "固まり"


def test_long_venue_stop_is_restarted_as_a_safety():
    long = control.QUIET_LIMIT_S + 1
    assert _state(_fresh(follow_age=long, peer_age=long)) == "固まり"


def test_missing_process_is_stopped_even_when_peer_is_quiet():
    assert control.status([LEADLAG], [], _fresh())[0].state == "停止"


def test_repo_registry_pairs_leadlag_follow_with_the_price_recorder():
    got = {s.name: s for s in load_registry(Path("config/services.toml"))}
    assert got["leadlag"].quiet_with == (("leadlag-follow", "price", "gmo_crypto"),)


def test_any_matching_peer_pair_can_explain_the_stall():
    two = Service(
        name="leadlag",
        title="先行遅行",
        args=("record-leadlag",),
        freshness=("leadlag-follow",),
        quiet_with=(
            ("leadlag-follow", "price", "unknown"),
            ("leadlag-follow", "price", "gmo_crypto"),
        ),
    )
    assert control.status([two], PROCS, _fresh())[0].state == "先方停止"
