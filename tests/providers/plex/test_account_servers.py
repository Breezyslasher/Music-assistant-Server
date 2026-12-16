"""Tests for connecting to a Plex server from the account's server list (local, remote, relay)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import requests
from music_assistant_models.errors import LoginFailed, SetupFailedError
from plexapi.exceptions import BadRequest, NotFound

from music_assistant.providers.plex import PlexProvider
from music_assistant.providers.plex.constants import (
    CONF_AUTH_TOKEN,
    CONF_LIBRARY_ID,
    CONF_LOCAL_SERVER_IP,
    CONF_LOCAL_SERVER_PORT,
    CONF_LOCAL_SERVER_SSL,
    CONF_LOCAL_SERVER_VERIFY_CERT,
    CONF_SERVER_ID,
    SERVER_CHOICE_MANUAL,
    SERVER_CONNECT_TIMEOUT,
)
from music_assistant.providers.plex.helpers import (
    CONF_LIBRARY_TYPE,
    SUPPORTED_FEATURES,
    PlexAccountServer,
    PlexSectionInfo,
    PlexServerAccessError,
    connect_account_server,
    list_account_servers,
)
from music_assistant.providers.plex.setup_flow import run_setup

ACCOUNT_TOKEN = "account-token"
SERVER_TOKEN = "server-token"
SERVER_ID = "server-abc"
RELAY_URL = "https://10-0-0-1.abc.plex.direct:8443"

SECTION = PlexSectionInfo(
    display_name="Server / Music",
    section_title="Music",
    server_name="Server",
    section_type="artist",
    is_tracking_progress=False,
)


def _connection(uri: str, relay: bool) -> SimpleNamespace:
    return SimpleNamespace(uri=uri, httpuri=uri.replace("https", "http"), relay=relay)


def _resource(
    machine_id: str = SERVER_ID,
    name: str = "Server",
    owned: bool = True,
    provides: str = "server",
    access_token: str | None = SERVER_TOKEN,
) -> MagicMock:
    """Build a plex.tv resource as returned by MyPlexAccount.resources()."""
    resource = MagicMock()
    resource.clientIdentifier = machine_id
    resource.name = name
    resource.owned = owned
    resource.provides = provides
    resource.accessToken = access_token
    resource.connections = [_connection(RELAY_URL, relay=True)]
    return resource


def _account(resources: list[MagicMock] | Exception) -> MagicMock:
    account = MagicMock()
    if isinstance(resources, Exception):
        account.resources.side_effect = resources
    else:
        account.resources.return_value = resources
    return account


# --- helpers ----------------------------------------------------------------------------


def test_list_account_servers_lists_servers_owned_first() -> None:
    """Only servers are listed, the account's own first, then by name."""
    account = _account(
        [
            _resource("shared", "Alpha", owned=False),
            _resource("player", "Phone", provides="player"),
            _resource("own", "Zulu", owned=True),
        ]
    )
    servers = list_account_servers(ACCOUNT_TOKEN, myplex_account=account)
    assert servers == [
        PlexAccountServer(server_id="own", name="Zulu", owned=True),
        PlexAccountServer(server_id="shared", name="Alpha", owned=False),
    ]


def test_list_account_servers_plex_tv_error_is_access_error() -> None:
    """A plex.tv failure is an access error."""
    with pytest.raises(PlexServerAccessError):
        list_account_servers(ACCOUNT_TOKEN, myplex_account=_account(BadRequest("(401)")))


def test_connect_account_server_tries_plex_tv_connections() -> None:
    """The chosen server is reached through its plex.tv connections, relay included."""
    resource = _resource()
    resource.connect.return_value = MagicMock(_baseurl=RELAY_URL)
    other = _resource("other-server")
    server = connect_account_server(
        ACCOUNT_TOKEN, SERVER_ID, myplex_account=_account([other, resource])
    )
    assert server._baseurl == RELAY_URL
    resource.connect.assert_called_once_with(timeout=SERVER_CONNECT_TIMEOUT)
    other.connect.assert_not_called()


def test_connect_account_server_no_connection_answers() -> None:
    """When no connection answers, the server is unreachable."""
    resource = _resource()
    resource.connect.side_effect = NotFound("Unable to connect to resource: Server")
    with pytest.raises(requests.exceptions.ConnectionError):
        connect_account_server(ACCOUNT_TOKEN, SERVER_ID, myplex_account=_account([resource]))


@pytest.mark.parametrize(
    "resources",
    [
        pytest.param([], id="not-listed"),
        pytest.param([_resource(access_token=None)], id="no-access-token"),
        pytest.param(BadRequest("(401) unauthorized"), id="plex.tv-error"),
    ],
)
def test_connect_account_server_without_access(resources: list[MagicMock] | Exception) -> None:
    """A server the account cannot use is an access error, and nothing is connected."""
    with pytest.raises(PlexServerAccessError):
        connect_account_server(ACCOUNT_TOKEN, SERVER_ID, myplex_account=_account(resources))


# --- provider connection ----------------------------------------------------------------


def _make_provider(setup_data: dict[str, Any]) -> PlexProvider:
    """Create a PlexProvider with the given setup data."""
    mock_mass = MagicMock()
    mock_config = MagicMock()
    mock_config.instance_id = "plex_instance_1"
    config_values = {"library_type": "music", "log_level": "INFO"}
    mock_config.get_value = lambda key, default=None: config_values.get(key, default)
    mock_mass.config.get = lambda key, default=None: (
        setup_data if str(key).endswith("/setup_data") else default
    )
    mock_mass.config.get_raw_provider_config_value = lambda _instance_id, _key: None
    mock_mass.config.decrypt_string = lambda value: value
    mock_manifest = MagicMock()
    mock_manifest.type = "music"
    mock_manifest.domain = "plex"
    provider = PlexProvider(mock_mass, mock_manifest, mock_config, SUPPORTED_FEATURES)
    provider.get_myplex_account_and_refresh_token = AsyncMock(  # type: ignore[method-assign]
        return_value=MagicMock()
    )
    provider._cleanup_stale_library_mappings = AsyncMock()  # type: ignore[method-assign]
    return provider


def _account_server_setup(**extra: Any) -> dict[str, Any]:
    return {
        CONF_AUTH_TOKEN: ACCOUNT_TOKEN,
        CONF_SERVER_ID: SERVER_ID,
        CONF_LIBRARY_ID: "Server / Music",
        CONF_LIBRARY_TYPE: "music",
        **extra,
    }


async def test_provider_connects_to_account_server() -> None:
    """A server picked from the account is reached through plex.tv, not a stored address."""
    provider = _make_provider(
        # an address stored by an earlier setup is ignored once a server is picked
        _account_server_setup(
            **{
                CONF_LOCAL_SERVER_IP: "192.168.1.77",
                CONF_LOCAL_SERVER_PORT: 32400,
                CONF_LOCAL_SERVER_SSL: True,
                CONF_LOCAL_SERVER_VERIFY_CERT: False,
            }
        )
    )
    with (
        patch(
            "music_assistant.providers.plex.connect_account_server",
            return_value=MagicMock(_baseurl=RELAY_URL),
        ) as connect,
        patch("music_assistant.providers.plex.PlexServer") as plex_server,
    ):
        await provider.handle_async_init()
    assert connect.call_args.args == (ACCOUNT_TOKEN, SERVER_ID)
    plex_server.assert_not_called()
    assert provider._baseurl == RELAY_URL
    # plex.direct connections have valid certificates
    assert provider._verify_ssl is True


async def test_provider_unreachable_account_server_fails_setup() -> None:
    """A server none of whose connections answer fails to load, to be retried later."""
    provider = _make_provider(_account_server_setup())
    with (
        patch(
            "music_assistant.providers.plex.connect_account_server",
            side_effect=requests.exceptions.ConnectionError("unreachable"),
        ),
        pytest.raises(SetupFailedError),
    ):
        await provider.handle_async_init()


async def test_provider_account_server_without_access_is_login_failure() -> None:
    """A server the account lost access to is a login failure."""
    provider = _make_provider(_account_server_setup())
    with (
        patch(
            "music_assistant.providers.plex.connect_account_server",
            side_effect=PlexServerAccessError("no access"),
        ),
        pytest.raises(LoginFailed),
    ):
        await provider.handle_async_init()


async def test_provider_without_server_id_connects_by_address() -> None:
    """A server entered by hand (setup data from before the server list) keeps its address."""
    provider = _make_provider(
        {
            CONF_AUTH_TOKEN: ACCOUNT_TOKEN,
            CONF_LOCAL_SERVER_IP: "192.168.1.77",
            CONF_LOCAL_SERVER_PORT: 32400,
            CONF_LOCAL_SERVER_SSL: False,
            CONF_LOCAL_SERVER_VERIFY_CERT: False,
            CONF_LIBRARY_ID: "Server / Music",
            CONF_LIBRARY_TYPE: "music",
        }
    )
    with (
        patch("music_assistant.providers.plex.connect_account_server") as connect,
        patch(
            "music_assistant.providers.plex.resolve_server_auth_token",
            return_value=SERVER_TOKEN,
        ),
        patch("music_assistant.providers.plex.PlexServer") as plex_server,
    ):
        await provider.handle_async_init()
    connect.assert_not_called()
    assert plex_server.call_args.args == ("http://192.168.1.77:32400", SERVER_TOKEN)


# --- setup flow -------------------------------------------------------------------------


class _FlowSession:
    """Minimal setup session that answers every form with the given server choices."""

    def __init__(self, server_choices: list[str], setup_data: dict[str, Any] | None = None):
        self.mass = MagicMock()
        self.mass.config.get = lambda _key, default=None: default
        self.context = SimpleNamespace(setup_data=setup_data or {}, instance_id=None)
        self.server_choices = list(server_choices)
        self.forms: list[tuple[str, dict[str, Any] | None]] = []
        self.entries: dict[str, list[Any]] = {}
        self.finished: dict[str, Any] | None = None

    async def form(
        self,
        entries: list[Any],
        step_id: str,
        errors: dict[str, Any] | None = None,
        last_step: bool = False,
    ) -> dict[str, Any]:
        self.forms.append((step_id, errors))
        self.entries[step_id] = entries
        if step_id == "account_server":
            return {CONF_SERVER_ID: self.server_choices.pop(0)}
        if step_id == "server":
            return {
                CONF_LOCAL_SERVER_IP: "192.168.1.77",
                CONF_LOCAL_SERVER_PORT: 32400,
                CONF_LOCAL_SERVER_SSL: False,
                CONF_LOCAL_SERVER_VERIFY_CERT: False,
            }
        return {CONF_LIBRARY_ID: "Server / Music", CONF_LIBRARY_TYPE: "music"}

    async def progress_until(self, awaitable: Any, **_kwargs: Any) -> Any:
        return await awaitable

    async def finish(self, data: dict[str, Any]) -> None:
        self.finished = data


SERVERS = [
    PlexAccountServer(server_id=SERVER_ID, name="Server", owned=True),
    PlexAccountServer(server_id="shared", name="Friend", owned=False),
]


async def _run_account_setup(
    session: _FlowSession,
    account_sections: AsyncMock,
    servers: list[PlexAccountServer] | Exception = SERVERS,
) -> AsyncMock:
    """Run the setup flow signed in, with the given account servers; return get_section_info."""
    address_sections = AsyncMock(return_value=[SECTION])
    list_servers = (
        MagicMock(side_effect=servers)
        if isinstance(servers, Exception)
        else MagicMock(return_value=servers)
    )
    with (
        patch(
            "music_assistant.providers.plex.setup_flow._authenticate",
            AsyncMock(return_value=ACCOUNT_TOKEN),
        ),
        patch("music_assistant.providers.plex.setup_flow.list_account_servers", list_servers),
        patch(
            "music_assistant.providers.plex.setup_flow.discover_local_servers",
            AsyncMock(return_value=(None, None)),
        ),
        patch(
            "music_assistant.providers.plex.setup_flow.get_account_server_section_info",
            account_sections,
        ),
        patch("music_assistant.providers.plex.setup_flow.get_section_info", address_sections),
    ):
        await run_setup(session)  # type: ignore[arg-type]
    return address_sections


async def test_setup_flow_picks_server_from_account() -> None:
    """A signed-in user picks a server from the account and no address is asked for."""
    session = _FlowSession([SERVER_ID])
    account_sections = AsyncMock(return_value=[SECTION])
    address_sections = await _run_account_setup(session, account_sections)
    assert [step for step, _ in session.forms] == ["account_server", "library"]
    options = session.entries["account_server"][0].options
    assert [option.value for option in options] == [SERVER_ID, "shared", SERVER_CHOICE_MANUAL]
    account_sections.assert_awaited_once_with(ACCOUNT_TOKEN, SERVER_ID)
    address_sections.assert_not_called()
    assert session.finished is not None
    assert session.finished[CONF_SERVER_ID] == SERVER_ID
    assert CONF_LOCAL_SERVER_IP not in session.finished


async def test_setup_flow_manual_choice_asks_for_address() -> None:
    """Choosing to enter the address shows the server form and clears a picked server."""
    session = _FlowSession([SERVER_CHOICE_MANUAL], setup_data={CONF_SERVER_ID: SERVER_ID})
    account_sections = AsyncMock()
    address_sections = await _run_account_setup(session, account_sections)
    assert [step for step, _ in session.forms] == ["account_server", "server", "library"]
    account_sections.assert_not_called()
    address_sections.assert_awaited_once()
    assert session.finished is not None
    assert session.finished[CONF_SERVER_ID] == ""
    assert session.finished[CONF_LOCAL_SERVER_IP] == "192.168.1.77"


async def test_setup_flow_unreachable_account_server_asks_again() -> None:
    """A server none of whose connections answer gives an error on the server choice."""
    session = _FlowSession([SERVER_ID, "shared"])
    account_sections = AsyncMock(
        side_effect=[requests.exceptions.ConnectionError("unreachable"), [SECTION]]
    )
    await _run_account_setup(session, account_sections)
    assert session.forms[:2] == [
        ("account_server", None),
        ("account_server", {"base": "cannot_connect_account_server"}),
    ]
    assert session.finished is not None
    assert session.finished[CONF_SERVER_ID] == "shared"


async def test_setup_flow_without_account_servers_asks_for_address() -> None:
    """When plex.tv lists no servers (or fails), the address is entered by hand."""
    session = _FlowSession([])
    await _run_account_setup(session, AsyncMock(), servers=PlexServerAccessError("plex.tv"))
    assert [step for step, _ in session.forms] == ["server", "library"]
    assert session.finished is not None
    assert session.finished[CONF_SERVER_ID] == ""


async def test_setup_flow_reconfigure_keeps_manual_default() -> None:
    """Reconfiguring a server entered by hand preselects entering the address."""
    session = _FlowSession([SERVER_CHOICE_MANUAL], setup_data={CONF_LOCAL_SERVER_IP: "10.0.0.2"})
    await _run_account_setup(session, AsyncMock())
    assert session.entries["account_server"][0].value == SERVER_CHOICE_MANUAL
