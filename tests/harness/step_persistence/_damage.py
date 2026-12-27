"""Damage a SQLite step store's keyed messages the ways a hand edit, a lost row or a corrupted one would."""

import hashlib
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Literal

Damage = Literal['edited', 'missing', 'unparsable']
DAMAGES: tuple[Damage, ...] = ('edited', 'missing', 'unparsable')

_UNPARSABLE = '{"kind":"note","text":"keep the files"}'


def damage_step_messages(database: Path, damage: Damage, *, containing: str = 'keep the files') -> None:
    """Damage every stored message that holds `containing`."""
    with closing(sqlite3.connect(database, isolation_level=None)) as connection:
        keys = connection.execute(
            'SELECT sha256 FROM snapshot_messages WHERE instr(message, ?)', (containing,)
        ).fetchall()
        assert keys
        for (key,) in keys:
            if damage == 'edited':
                connection.execute(
                    "UPDATE snapshot_messages SET message = replace(message, 'keep', 'drop') WHERE sha256 = ?", (key,)
                )
            elif damage == 'missing':
                connection.execute('DELETE FROM snapshot_messages WHERE sha256 = ?', (key,))
            else:
                # A row that matches its key and is not a message.
                new_key = hashlib.sha256(_UNPARSABLE.encode()).hexdigest()
                connection.execute(
                    'UPDATE OR REPLACE snapshot_messages SET sha256 = ?, message = ? WHERE sha256 = ?',
                    (new_key, _UNPARSABLE, key),
                )
                connection.execute('UPDATE snapshot_message_refs SET sha256 = ? WHERE sha256 = ?', (new_key, key))
