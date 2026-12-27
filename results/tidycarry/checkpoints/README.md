# Lucas's models of the arena: B (V3_MB_keep, 4 runs) and its control D (V3_MA_PL_B, 4 runs)

The eight runs that played the arena of Dec 27, 2026 (`poster/data/arena/`). Each folder holds the four files the loader needs:
`model.zip` (PPO policy, Stable-Baselines3), `vecnormalize.pkl` (the observation scaling that belongs to it), `cmd.txt` (the training
command and every argument) and `lineage.json` (which start robot and partners the run met: root s30, partners s31 and s65 for B).

`model.zip` and `vecnormalize.pkl` are byte for byte the files of the arena (sha256 as in `poster/data/arena/manifest.json`).
In `cmd.txt` and in B's `lineage.json` the training host's folder in front of `runs/who-leads/` was cut (nothing else), so these have
another sha256 than the manifest; both are listed below. The arena runner compares hashes: to resume that very run it needs the
original files, to load and play the models these do.

Load: `experiments/arena/agents.py` on branch `crasni/arena`; the 3D demo reads this folder too.
B and D continue the same start robot (V3_GP_all_s30). None of them met a test root.

| run | file | sha256 here | sha256 in the arena's manifest |
|---|---|---|---|
| PLB_s1 | `V3_MA_PL_B_s1/model.zip` | `40dc3c11826b6b90e88c6c4910d1d21eae3ae08bbe7a77a572209d132c690942` | same |
| PLB_s1 | `V3_MA_PL_B_s1/vecnormalize.pkl` | `8d1dbc4e4e6314015ddff7bf0e9b77dfe5f320ab04734c44ef80cf31385d405c` | same |
| PLB_s1 | `V3_MA_PL_B_s1/cmd.txt` | `6dac1d31e462e8047886f48f76c5b52acf4269daf4c84951af3cb11cd082053c` | `d995bc9faeb6cd2588eadd38c038c19c6b98563c932f8107ff64a6d2f4f46ddf` |
| PLB_s1 | `V3_MA_PL_B_s1/lineage.json` | `b46cbc4516b4a613ff878d999b81be268f630d66371492b106e2e8b24b8ee91b` | same |
| PLB_s2 | `V3_MA_PL_B_s2/model.zip` | `d203f67e191112ef7fcacf3fc5723f699cfe1c82b3170967bf3db91c4f3f98f4` | same |
| PLB_s2 | `V3_MA_PL_B_s2/vecnormalize.pkl` | `221c28e26d8ea2e77fb4a13159798e561ba4ac4eda97c6d7d0eacba7abb1179b` | same |
| PLB_s2 | `V3_MA_PL_B_s2/cmd.txt` | `edca49ac367d3de9eed901ae082b766f817c48861b32710df5733506165126b7` | `7a8bb6b19f1fdf3de665daa6d085a71e3bc5978dcebecb15dbb488dfc7ebb29c` |
| PLB_s2 | `V3_MA_PL_B_s2/lineage.json` | `b46cbc4516b4a613ff878d999b81be268f630d66371492b106e2e8b24b8ee91b` | same |
| PLB_s3 | `V3_MA_PL_B_s3/model.zip` | `4bf403f76aff21141a1006d0848a8dcee040756e46dda17d887749ff0db59156` | same |
| PLB_s3 | `V3_MA_PL_B_s3/vecnormalize.pkl` | `3439c69f213b97f609f93e66a9a6bcbd958b48cd14eb1deba47a786eed66a0b3` | same |
| PLB_s3 | `V3_MA_PL_B_s3/cmd.txt` | `7c47245927aa4d57f9ec508f42c2ebdc17e6c862887059ce440e0ede42fdc543` | `ead9c3952f4a1301d97a404c6bb06019919ca567a1e23e39cf0f766b4e5a2ec5` |
| PLB_s3 | `V3_MA_PL_B_s3/lineage.json` | `b46cbc4516b4a613ff878d999b81be268f630d66371492b106e2e8b24b8ee91b` | same |
| PLB_s4 | `V3_MA_PL_B_s4/model.zip` | `4d0c166bdb18eda41b7f174c024e91f7ed9f26db6fbac07a2e5336ee38b4bac1` | same |
| PLB_s4 | `V3_MA_PL_B_s4/vecnormalize.pkl` | `b0398f3e488ff2af9f29275927c489552e7e544c5ed487e5cdb0ff106c11ed25` | same |
| PLB_s4 | `V3_MA_PL_B_s4/cmd.txt` | `908eb742ee279ea5f9aa32e66b61a8051ff12c72b447c55b6d82053dd69bc38f` | `f2490ab918f24b8d4eacc658dfde8cfafcdbd6964dcdebf547fe8be2f04fb947` |
| PLB_s4 | `V3_MA_PL_B_s4/lineage.json` | `b46cbc4516b4a613ff878d999b81be268f630d66371492b106e2e8b24b8ee91b` | same |
| keep_s1 | `V3_MB_keep_s1/model.zip` | `496c1302f421d38e0a095d250e2342111feff9df6ba3eb20db8e290e33377881` | same |
| keep_s1 | `V3_MB_keep_s1/vecnormalize.pkl` | `3d4bb1eeec1c012cedd0cc2ff4b8d980c14b5bbb4b6d9045f067b6c59413e7d8` | same |
| keep_s1 | `V3_MB_keep_s1/cmd.txt` | `33120c157d59a1b338f7a9ff61d07f75cd830786e1e568255e5d69d0e119b510` | `28837af6e7420c23cc3f1b3b4239706475c778095593233c4111320be1d03caa` |
| keep_s1 | `V3_MB_keep_s1/lineage.json` | `6e7949f10ee2d27bcbf8ce3510756724860d2b3ca7162a78d87783cb1240cf21` | `73bde225ba047c045bd6655cc63b53e203f18b05159fb4d6c3329a189023e7c0` |
| keep_s2 | `V3_MB_keep_s2/model.zip` | `5319a8b94cbd89449ec333fdf288438a29cfa7602ab13531fbf1a3881aeb996c` | same |
| keep_s2 | `V3_MB_keep_s2/vecnormalize.pkl` | `ea3f961b8328c84f34ba7e52469d9fb9c447b2cf919cae0f206687c322524968` | same |
| keep_s2 | `V3_MB_keep_s2/cmd.txt` | `de1abfaaa010f67df83f0c69deb925cd8b51cb83d5ff02100a1334da94c5f2a4` | `a93caca693b8c60eae57430923931d9222f7fe91dda9dd5b754013ee403bc886` |
| keep_s2 | `V3_MB_keep_s2/lineage.json` | `6e7949f10ee2d27bcbf8ce3510756724860d2b3ca7162a78d87783cb1240cf21` | `73bde225ba047c045bd6655cc63b53e203f18b05159fb4d6c3329a189023e7c0` |
| keep_s3 | `V3_MB_keep_s3/model.zip` | `db4d9d9879fca02b9c8ba7cd75db4529e8dcdc0e453f079fc00ecc549883474e` | same |
| keep_s3 | `V3_MB_keep_s3/vecnormalize.pkl` | `4044a141661665d2e0ba6069fe8d9de8dfa093d68c439a2277c666a5331c8122` | same |
| keep_s3 | `V3_MB_keep_s3/cmd.txt` | `2ac274db2971507d3415afa0a65a61808a998866fb9deb7400587437e98a8824` | `a56c346c357dd0d4db9efe2231361f1b4fd5596389560ace5fd6fbbd70db6756` |
| keep_s3 | `V3_MB_keep_s3/lineage.json` | `6e7949f10ee2d27bcbf8ce3510756724860d2b3ca7162a78d87783cb1240cf21` | `73bde225ba047c045bd6655cc63b53e203f18b05159fb4d6c3329a189023e7c0` |
| keep_s4 | `V3_MB_keep_s4/model.zip` | `810f3d7bf2bcc3fad38b09b0d479078cedce29df0a3f4134cc1ddc4561044b54` | same |
| keep_s4 | `V3_MB_keep_s4/vecnormalize.pkl` | `f8e572f3ae514c4973aa61aa72970ebc7a7c8f685245909bd20ece711f595524` | same |
| keep_s4 | `V3_MB_keep_s4/cmd.txt` | `1ae5decff9c9049505cab382d6de4dadfb912c606645ae189e680fd3605684e4` | `4104a395c5296779d8d7aa10f223b075a90b7d93ba6509ee9345ef32b22d1890` |
| keep_s4 | `V3_MB_keep_s4/lineage.json` | `6e7949f10ee2d27bcbf8ce3510756724860d2b3ca7162a78d87783cb1240cf21` | `73bde225ba047c045bd6655cc63b53e203f18b05159fb4d6c3329a189023e7c0` |
