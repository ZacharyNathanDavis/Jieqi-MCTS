# Historical match records

[简体中文](README.md) | **English**

| Directory | Our version | Completed result | Conditions and limits |
|---|---|---|---|
| `pika_cnn_20261119` | Frozen CNN epoch03 | 300 games: 192 wins, 104 losses, 4 draws; **64.67% score** | One second per side; Pika Jieqi received observer FEN and legal root moves, without the full repetition history. |
| `pika_nbt3_epoch03_20261127` | NBT3 ABJ epoch03 | 300 games: 241 wins, 58 losses, 1 draw; **80.50% score** | Historical ABJ3 with its corresponding search/rules; not SP1 or epoch04. Similar Pika protocol limits apply. |
| `jqe_sp1_20261130` | Published ABJ6 → SP1 | 117 completed games: 51 wins, 63 losses, 3 draws; **44.87% score** | Planned 300-game run was stopped; two unfinished games were excluded. jqe observer-history protocol was checked. |

`game_*.json` retains the original game bytes, including deal seeds, moves, observer/count diagnostics and terminal replay information. `identity.json` records per-game SHA256. Only terminal games were copied; no games were fabricated or replayed to create new match results. Opponent executables and weights are excluded.

Seeds and private identities in these **completed research games** support offline reconstruction. The live human-play UI does not send referee-only hidden information to the browser. Public administrative metadata has personal path prefixes replaced; see [redaction provenance](../docs/publication-redactions.json).

Models, search and protocols differ between events, so score differences cannot be assigned to one algorithmic change. The publication checks recounted games, scores, lengths and hashes. Historical full-rule replay evidence remains in each event's original analysis/report.
