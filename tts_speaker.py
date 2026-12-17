"""tts_speaker.py - who is speaking: a nickname per agent session, and when to announce it.

When several agents share the speakers, the listener needs to know who talks. So speech starts
with a short announcement - "Hey, Otto here, working on CosyVoice." - whenever the speaker
changes (or its name), or when nobody has spoken for ANNOUNCE_AFTER seconds. tts_mcp.py does the speaking;
this module (stdlib only) keeps the shared state, so that all MCP server processes - one per
OpenCode directory or Claude Code session - agree on it.

A speaker is a key: the OpenCode session ID that comes with each tool call, else "pid-<pid>"
(a client that starts one MCP server per session). Its nickname comes from NAMES - male names
for male voices, female for female, neutral for a mix - chosen by a hash of the key and
skipped while another recent speaker has it; the user can set one instead (in OpenCode:
/speech name Max).

Files in the daemon's run directory (.daemon/):
    speakers.json         {"names": {key: {"name": str, "used": time}},
                           "last": {"key": str, "name": str, "at": time}}
                          ("names" holds the automatic names; opencode-plugin/ reads it, too)
    speakers.lock         lock for speakers.json (flock)
    speaker-names/<key>   a name the user chose (written by opencode-plugin/); wins over NAMES
"""
import contextlib
import fcntl
import hashlib
import json
import os
import re
import time

# First names spelled the same in English and German, by the gender of the voices in use (see
# names_for), all spoken clearly: of each name's announcement, synthesized three times per
# language, Whisper heard the name right in at least five of the six takes (2026-12-17; Lotte,
# Lena, Frida and Arthur scored lower, and Leo rhymes with Theo).
NAMES = {
    'male': ('Otto', 'Emil', 'Hugo', 'Felix', 'Oskar', 'Theo', 'Paul', 'Max', 'Erik', 'Karl',
             'Anton', 'Jonas', 'Simon', 'Martin', 'Adam', 'Oliver', 'Robert', 'Walter', 'Linus'),
    'female': ('Ida', 'Greta', 'Elsa', 'Clara', 'Mia', 'Rosa', 'Nina', 'Emma', 'Anna', 'Lisa'),
    'neutral': ('Alex', 'Kim', 'Robin', 'Sam', 'Kai', 'Toni', 'Luca', 'Mika', 'Chris', 'Charlie'),
}
ANNOUNCE_AFTER = 600  # seconds of silence after which the same speaker is announced again
NAME_HELD = 12 * 3600  # a name stays with its speaker this long after it last spoke
FORGET_AFTER = 7 * 24 * 3600  # registry entries and user-chosen names unused this long are removed
KEY = re.compile(r'[A-Za-z0-9_-]{1,128}')  # also a safe file name


def speaker_key(session_id=None):
    """The calling speaker's key: the client's session ID if it sent a usable one, else this
    process (clients without session IDs start one MCP server per session)."""
    if isinstance(session_id, str) and KEY.fullmatch(session_id):
        return session_id
    return f'pid-{os.getpid()}'


def names_for(genders):
    """The names that fit voices of these genders ('male', 'female', None for unknown): their
    gender's list if all have the same one, else the neutral list (a mix, or an unknown)."""
    genders = set(genders)
    return NAMES[genders.pop()] if len(genders) == 1 and genders <= {'male', 'female'} else NAMES['neutral']


def valid_name(name):
    """A name for speech: letters, with single spaces, hyphens or apostrophes between them."""
    return bool(re.fullmatch(r"[^\W\d_]+(?:['\- ][^\W\d_]+)*", name)) and len(name) <= 24


def project_name(directory=None, home=None):
    """The project being worked on, as it should be spoken: the name of the Git checkout that
    contains `directory` (default: the current one), else of the directory itself - with
    dashes, underscores and dots as spaces, and camelCase split ("office-pi" -> "office pi",
    "MagicMirror" -> "Magic Mirror"). Empty for the home directory and /: no project."""
    directory = os.path.realpath(directory or os.getcwd())
    home = os.path.realpath(home or os.path.expanduser('~'))
    candidate = directory
    while candidate not in (home, os.path.dirname(candidate)):  # stop at home and at /
        if os.path.exists(os.path.join(candidate, '.git')):
            directory = candidate
            break
        candidate = os.path.dirname(candidate)
    if directory in (home, os.path.dirname(directory)):
        return ''
    words = re.sub(r'(?<=[a-z])(?=[A-Z])', ' ', os.path.basename(directory))
    return ' '.join(re.split(r'[-_.\s]+', words)).strip()


def announcement(name, project, lang, again=False):
    """What to say before the speech, in its language ('de' or else English). again: for a
    session that is back after a break ("Hey, Otto here again, ...")."""
    if lang == 'de':
        who = f'Hallo, hier ist wieder {name}' if again else f'Hallo, hier ist {name}'
        return f'{who}, ich arbeite an {project}.' if project else f'{who}.'
    who = f'Hey, {name} here again' if again else f'Hey, {name} here'
    return f'{who}, working on {project}.' if project else f'{who}.'


class Speakers:
    """The shared speaker state in run_dir. Each method takes the lock, so separate processes
    can call them at any time; the times are seconds since the epoch (`now` is for tests)."""

    def __init__(self, run_dir):
        self.run_dir = run_dir
        self.path = os.path.join(run_dir, 'speakers.json')
        self.chosen_dir = os.path.join(run_dir, 'speaker-names')

    @contextlib.contextmanager
    def _state(self, write=True):
        os.makedirs(self.run_dir, exist_ok=True)
        fd = os.open(os.path.join(self.run_dir, 'speakers.lock'), os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                with open(self.path) as f:
                    state = json.load(f)
                if not isinstance(state.get('names'), dict):
                    raise ValueError('no names')
            except (OSError, ValueError, AttributeError):
                state = {'names': {}, 'last': None}  # missing or damaged: start afresh
            yield state
            if write:
                tmp = f'{self.path}.{os.getpid()}.tmp'
                with open(tmp, 'w') as f:
                    json.dump(state, f, indent=1)
                os.replace(tmp, self.path)
        finally:
            os.close(fd)

    def chosen(self, key):
        """The name the user chose for this speaker, or None."""
        try:
            with open(os.path.join(self.chosen_dir, key)) as f:
                name = f.read().strip()
            return name if valid_name(name) else None
        except (OSError, ValueError):
            return None

    def _chosen_names(self, now):
        """{key: name} of all user-chosen names; removes those unused for FORGET_AFTER."""
        names = {}
        with contextlib.suppress(OSError):
            for key in os.listdir(self.chosen_dir):
                path = os.path.join(self.chosen_dir, key)
                with contextlib.suppress(OSError):
                    if now - os.path.getmtime(path) > FORGET_AFTER:
                        os.remove(path)
                    elif (name := self.chosen(key)) is not None:
                        names[key] = name
        return names

    def name(self, key, pool=NAMES['neutral'], now=None):
        """This speaker's nickname: the one the user chose, else its automatic one - kept from
        before if it is in `pool` (see names_for), else a new one from the pool that no other
        speaker of the last NAME_HELD seconds has. The registry holds automatic names only, so
        dropping a choice brings the old name back."""
        now = time.time() if now is None else now
        with self._state() as state:
            names = state['names']
            for other in [k for k, entry in names.items() if now - entry.get('used', 0) > FORGET_AFTER]:
                del names[other]
            chosen = self._chosen_names(now)
            auto = names.get(key, {}).get('name')
            if auto not in pool:  # none yet, or one for other voices: e.g. a female name for a male voice
                taken = {chosen.get(k) or e['name'] for k, e in names.items()
                         if k != key and now - e.get('used', 0) < NAME_HELD}
                taken |= {n for k, n in chosen.items() if k != key}
                start = int(hashlib.sha1(key.encode()).hexdigest(), 16) % len(pool)
                ring = pool[start:] + pool[:start]
                auto = next((n for n in ring if n not in taken), ring[0])
            names[key] = {'name': auto, 'used': now}
            if key in chosen:  # keep the user's choice alive while it is in use
                with contextlib.suppress(OSError):
                    os.utime(os.path.join(self.chosen_dir, key))
        return chosen.get(key) or auto

    def due(self, key, mode='change', name=None, now=None):
        """Announce this speaker, called `name`, before its next speech? mode: 'change' - when
        another speaker spoke last, or this one under another name, or nobody for
        ANNOUNCE_AFTER seconds; 'always'; 'off'."""
        if mode != 'change':
            return mode == 'always'
        now = time.time() if now is None else now
        with self._state(write=False) as state:
            last = state.get('last') or {}
        return (last.get('key') != key or (name is not None and last.get('name') != name)
                or now - last.get('at', 0) > ANNOUNCE_AFTER)

    def spoke(self, key, name=None, now=None):
        """Record that this speaker, called `name`, has just finished speaking."""
        now = time.time() if now is None else now
        with self._state() as state:
            state['last'] = {'key': key, 'name': name, 'at': now}

    def forget(self, key):
        """Remove a speaker (tests clean up after themselves with it)."""
        with self._state() as state:
            state['names'].pop(key, None)
            if (state.get('last') or {}).get('key') == key:
                state['last'] = None
        with contextlib.suppress(OSError):
            os.remove(os.path.join(self.chosen_dir, key))
