"""Read LeRobot metadata and Parquet records directly from a local ZIP."""
import json
from zipfile import ZipFile

import numpy as np
import pyarrow.parquet as pq


def inspect_dataset(path):
    with ZipFile(path) as archive:
        names = archive.namelist()
        infos = [n for n in names if n == "meta/info.json" or n.endswith("/meta/info.json")]
        if len(infos) != 1 or len(names) != len(set(names)):
            raise ValueError("Expected one unambiguous dataset")
        root = infos[0][:-len("meta/info.json")]
        info = json.loads(archive.read(infos[0]))
        files = sorted(n for n in names if n.startswith(root + "data/") and n.endswith(".parquet"))
        if not files:
            raise ValueError("Missing data Parquet")
        episodes = {}
        for name in files:
            with archive.open(name) as stream:
                table = pq.ParquetFile(stream)
                for batch in table.iter_batches(columns=["episode_index", "frame_index",
                                                         "observation.state", "action"]):
                    for row in batch.to_pylist():
                        ep = row["episode_index"]
                        frames = episodes.setdefault(ep, {})
                        index = row["frame_index"]
                        if index in frames:
                            raise ValueError(f"Duplicate frame {ep}/{index}")
                        pair = np.asarray([row["observation.state"], row["action"]], np.float32)
                        if pair.shape != (2, 6) or not np.isfinite(pair).all():
                            raise ValueError(f"Invalid joint data at {ep}/{index}")
                        frames[index] = pair
        total = sum(map(len, episodes.values()))
        if not total or total != info["total_frames"] or len(episodes) != info["total_episodes"]:
            raise ValueError("Metadata counts disagree with Parquet")
        d50 = any(n.startswith(root + "d50/ep_") for n in names)
        for ep, frames in episodes.items():
            if sorted(frames) != list(range(len(frames))):
                raise ValueError(f"Missing frame in episode {ep}")
            if d50:
                keys = info["features"]["observation.state"]["names"]
                lines = archive.read(root + f"d50/ep_{ep:06d}.jsonl").splitlines()
                if len(lines) != len(frames):
                    raise ValueError(f"D50 frame count mismatch in {ep}")
                for i, line in enumerate(lines):
                    row = json.loads(line)
                    pair = np.asarray([[row["q"][k] for k in keys], row["action"]], np.float32)
                    if (row["episode_index"], row["frame_index"]) != (ep, i) or not np.array_equal(pair, frames[i]):
                        raise ValueError(f"D50 mismatch at {ep}/{i}")
        return dict(episodes=len(episodes), frames=total, fps=info["fps"],
                    d50_checked=d50, video_files=sum(n.endswith(".mp4") for n in names))
