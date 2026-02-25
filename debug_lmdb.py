import lmdb
import numpy as np
import os

def check_lmdb_shapes(data_path):
    print(f"Checking LMDB at {data_path}")
    for fname in sorted(os.listdir(data_path)):
        path = os.path.join(data_path, fname)
        if not os.path.isdir(path) and not path.endswith('.lmdb'): # Ensure it treats directories or lmdb files correctly
             # LMDB environments are usually directories. If it's a file, it might be a lock file or data file.
             # lmdb.open expects a path to a directory containing data.mdb or the path to data.mdb itself if subdir=False
             # Based on dataset.py code: env = lmdb.open(path, ...)
             pass
        
        print(f"Opening {path}")
        try:
            env = lmdb.open(path, readonly=True, lock=False, readahead=False, meminit=False)
            with env.begin() as txn:
                # Check latents_shape
                latents_shape_bytes = txn.get("latents_shape".encode())
                if latents_shape_bytes:
                    print(f"  latents_shape stored in DB: {latents_shape_bytes.decode()}")
                
                # Check if 'img_shape' exists
                img_shape_bytes = txn.get("img_shape".encode())
                if img_shape_bytes:
                    img_shape_str = img_shape_bytes.decode()
                    print(f"  img_shape stored in DB: {img_shape_str}")
                else:
                    print("  No 'img_shape' key found.")

                # Iterate through some items to see actual sizes
                cursor = txn.cursor()
                count = 0
                for key, value in cursor:
                    key_str = key.decode()
                    if key_str.endswith('_data') and key_str.startswith('img_'):
                         # key format: img_{index}_data
                         # extract index
                         parts = key_str.split('_')
                         # img is part 0, data is last part. middle is index
                         idx = int(parts[1])
                         
                         data_len = len(value)
                         # Expected size for (480, 832, 3) uint8 is 480*832*3 = 1198080
                         expected_size = 480 * 832 * 3
                         if data_len != expected_size:
                             print(f"  Mismatch at index {idx}: size {data_len}, expected {expected_size}")
                             # Calculate what shape it might be
                             # 1158144 / 3 = 386048
                             # 386048 / 832 = 464
                             # So it seems it might be 464x832x3 ?
                             if data_len % 3 == 0:
                                 pixels = data_len // 3
                                 if pixels % 832 == 0:
                                     h = pixels // 832
                                     print(f"    Potential shape: ({h}, 832, 3)")
                         
                         count += 1
                         if count > 100: # Check first 100 images per shard to be safe, or if we want to find the specific one, we might need to search more.
                             pass 
                             # The error happened at some index. The user log doesn't explicitly say which index in the loop, 
                             # but "ValueError: cannot reshape array of size 1158144 into shape (480,832,3)"
                             # 1158144 is the size.
                
                # If we want to scan all to find the culprit:
                # The error message implies we hit one.
        except Exception as e:
            print(f"  Error opening/reading {path}: {e}")

# We need to know the data path. 
# In dataset.py: ShardingLMDBDataset is initialized with data_path.
# The user ran in /root/aicloud-data/Self-Forcing-Plus
# Based on configs, data_path is likely "data/lmdb"

if __name__ == "__main__":
    # Found LMDB at /root/aicloud-fs/real_data_skip/lmdb
    check_lmdb_shapes("/root/aicloud-fs/real_data_skip/lmdb")
