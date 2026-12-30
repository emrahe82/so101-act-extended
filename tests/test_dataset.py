import io
import json
import unittest
from zipfile import ZipFile

import pyarrow as pa
import pyarrow.parquet as pq

from so101_act.dataset import inspect_dataset


def sample(indices):
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        archive.writestr("meta/info.json", json.dumps(dict(total_frames=len(indices), total_episodes=1, fps=30)))
        data = dict(episode_index=[0]*len(indices), frame_index=indices)
        for key in ("action", "observation.state"):
            data[key] = [[0.0]*6]*len(indices)
        output = io.BytesIO()
        pq.write_table(pa.table(data), output)
        archive.writestr("data/chunk-000/file-000.parquet", output.getvalue())
    return buffer


class TestDataset(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(inspect_dataset(sample([0, 1]))["frames"], 2)

    def test_gap(self):
        with self.assertRaisesRegex(ValueError, "Missing frame"):
            inspect_dataset(sample([0, 2]))

    def test_duplicate(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            inspect_dataset(sample([0, 0]))
