# Random image split, seed 43

Sort the source manifest by frame_id and shuffle all rows with random.Random(43). Allocate 3039, 1218 and 1218 rows to train, val and test respectively. Each original image, its annotation JSON and any referenced crop were copied and verified by SHA-256.

Manifest paths are relative to the directory containing each manifest. Different versions of one observation can enter different splits. The manifest uses the paired_random_by_image mode in the project loader.
