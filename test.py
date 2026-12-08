import os

train_dir = r"AI-Art-dataset-main\data\raw\AI-ArtBench\train"
test_dir = r"AI-Art-dataset-main\data\raw\AI-ArtBench\test"

print("TRAIN:")
for name in sorted(os.listdir(train_dir)):
    if os.path.isdir(os.path.join(train_dir, name)):
        print(name)

print("\nTEST:")
for name in sorted(os.listdir(test_dir)):
    if os.path.isdir(os.path.join(test_dir, name)):
        print(name)