"""Data-integrity regressions for real terminal self-play and whole-deal holdouts."""
import copy,gzip,json,shutil,tempfile,unittest,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from learning.common import read,output_path,lock
from learning.records import catalog,load_game,validate_game,split,decode_features,action_id
EXAMPLE=ROOT/'examples/selfplay_smoke'

class LearningContracts(unittest.TestCase):
    def setUp(self):
        self.manifest=catalog(EXAMPLE);self.game=load_game(EXAMPLE/self.manifest['games'][0]['path'])

    def test_complete_real_games_and_disjoint_deals(self):
        self.assertEqual(len(self.manifest['games']),6)
        train={g['seed'] for g in self.manifest['games'] if g['split']=='train'}
        validation={g['seed'] for g in self.manifest['games'] if g['split']=='validation'}
        self.assertTrue(train and validation);self.assertFalse(train&validation)
        for row in self.manifest['games']:self.assertEqual(row['split'],split(row['seed']))

    def test_truncation_is_not_a_draw(self):
        game=copy.deepcopy(self.game);game['result']=0
        with self.assertRaisesRegex(ValueError,'terminal'):validate_game(game)

    def test_actor_value_sign_cannot_be_flipped(self):
        game=copy.deepcopy(self.game);game['positions'][0]['outcome']=1-game['positions'][0]['outcome']
        with self.assertRaisesRegex(ValueError,'value target'):validate_game(game)

    def test_visit_budget_cannot_be_relabelled(self):
        game=copy.deepcopy(self.game);game['positions'][0]['visit_counts'][0]+=1
        with self.assertRaisesRegex(ValueError,'Visit budget'):validate_game(game)

    def test_illegal_action_is_rejected(self):
        game=copy.deepcopy(self.game);game['positions'][0]['chosen_action']=-1
        with self.assertRaisesRegex(ValueError,'chosen action'):validate_game(game)

    def test_observer_byte_contract(self):
        b,g=decode_features(self.game['positions'][0]['features_hex'])
        self.assertEqual(b.shape,(18,10,9));self.assertEqual(g.shape,(20,))
        self.assertTrue(np.all(b[:16].sum(0)<=1))
        with self.assertRaisesRegex(ValueError,'260-byte'):decode_features('00')

    def test_tampered_compressed_game_is_detected(self):
        with tempfile.TemporaryDirectory() as td:
            target=Path(td)/'dataset';shutil.copytree(EXAMPLE,target)
            file=target/self.manifest['games'][0]['path']
            with file.open('ab') as stream:stream.write(b'tampered')
            with self.assertRaisesRegex(ValueError,'changed'):catalog(target)

    def test_plan_cannot_change_under_committed_games(self):
        with tempfile.TemporaryDirectory() as td:
            target=Path(td)/'dataset';shutil.copytree(EXAMPLE,target)
            p=target/'plan.json';plan=read(p);plan['simulations']+=1;p.write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError,'plan identity'):catalog(target)

    def test_source_and_frozen_outputs_protected(self):
        for path in [ROOT,ROOT/'models/overwrite',ROOT/'native/cache',ROOT/'baselines/anything',ROOT/'runs/../models/no']:
            with self.assertRaises(ValueError):output_path(path)
        self.assertEqual(output_path(ROOT/'runs/new'),ROOT/'runs/new')

    def test_black_action_reflects_actor_coordinates(self):
        self.assertEqual(action_id('a9a8',1),action_id('a0a1',0))
        with self.assertRaises(ValueError):action_id('bad!',0)

if __name__=='__main__':unittest.main()
