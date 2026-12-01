# Stage 1.5 Handoff (Hunza)

The ONNX file is now present at `models/stage1_5_efficientnet_v1.onnx`, with its SHA-256 recorded in `model_config.json`.
The route `POST /api/predict_stage1_5` has previously been tested with a small stand-in ONNX file. The actual model
artifact still needs an inference comparison against the validation images described below before its API predictions
can be considered verified.

**Confirmed by Hunza from `efficientnet.py` (already written into `models/model_config.json`):**
image size 224x224 (`tf.image.resize`), grayscale decoded and copied to 3 channels, no `/255` and no ImageNet mean/std (EfficientNet rescales inside),
one sigmoid output, malignant = label 1, trained on **full mammograms**. Keras vs ONNX check (Step 3) done on 20 validation images: max difference 2.09e-05.
Validation threshold for malignant recall >= 0.95: **0.20543016** (recall 0.951, precision 0.463, specificity 0.178, TN 49, FP 227, FN 10, TP 196).

**What is left:** verify this supplied ONNX artifact against the Keras model on the validation images in Step 3. For remote deployments, upload the verified file and set `"hf_url"` (its checksum is already configured locally).

The API preprocessing copies the training loader: grayscale decode, TensorFlow-style bilinear resize to 224x224 (no antialiasing), gray copied to 3 channels, 0-255 values.
Pillow's own resize antialiases and gives different pixels for a large mammogram, so the backend uses its own `tf_bilinear` resize, checked against `tf.image.resize`.
The Step 3 comparison cannot catch a preprocessing mismatch because it feeds already-resized arrays. Compare one real JPEG end to end (Step 4, last item).

## Why ONNX and not the `.keras` file

The free Render instance has 512 MB of RAM. TensorFlow alone needs most of that. ONNX Runtime is small and only runs the model.
The server was measured at about 220 MB of RAM with all three routes active (using the stand-in model); a real EfficientNet adds
to that, so check Render's memory graph after deploying. The `.keras` and `.h5` files stay on Hugging Face for your report.

## Step 1. Answer these from the notebook (stage-1.5-EfficientNet.ipynb)

Write the answers into `models/model_config.json` under `"stage1_5"`:

| Question | Where to look | Config key |
|---|---|---|
| Image size used for training (for example 224x224 or 300x300) | the `image_size` / `target_size` or the first layer | read automatically from the ONNX file |
| How were pixel values scaled? None (0-255, EfficientNet rescales inside), divided by 255, or ImageNet mean/std | the data pipeline and `include_preprocessing` | `"preprocessing": "raw_0_255"` / `"rescale_0_1"` / `"imagenet"` |
| Final layer: 1 unit with sigmoid, or 2 units with softmax | `model.summary()` | `"output": "sigmoid"` / `"softmax"` / `"logit"` |
| If softmax: which index is malignant | the class order in the data loader | `"malignant_index": 1` |
| Threshold chosen for recall >= 0.95 | the evaluation section | `"threshold"` and `"threshold_source": "notebook"` |
| `tf.__version__` and `keras.__version__` | print them in Colab | needed if the export fails |
| What is inside `stage-1.5-efficientnet_finetuned.pkl`? | open it in a notebook | tell Ali/Salman, it is not used by the API |

If the first answer (preprocessing) is wrong, every prediction is quietly wrong, so check it with Step 3.

## Step 2. Export to ONNX (run in Colab, where TensorFlow is installed)

These cells have **not been run by me** (there is no TensorFlow in my environment). TF/Keras versions differ, so expect to adjust.

Option A, direct conversion:
```python
!pip install -q tf2onnx onnx onnxruntime
import tensorflow as tf, tf2onnx
model = tf.keras.models.load_model("stage-1.5-efficientnet_finetuned.keras")
print(model.input_shape, model.output_shape)
spec = (tf.TensorSpec((None,) + tuple(model.input_shape[1:]), tf.float32, name="input"),)
tf2onnx.convert.from_keras(model, input_signature=spec, opset=17,
                           output_path="stage1_5_efficientnet_v1.onnx")
```

Option B, if A fails with a Keras 3 error: export a SavedModel first, then convert it.
```python
model.export("stage15_savedmodel")                       # Keras 3
!python -m tf2onnx.convert --saved-model stage15_savedmodel --output stage1_5_efficientnet_v1.onnx --opset 17
```

## Step 3. Prove the ONNX file gives the same answers as the Keras model

Do not skip this. Use at least 20 real validation images, including malignant ones.
```python
import numpy as np, onnxruntime as ort
sess = ort.InferenceSession("stage1_5_efficientnet_v1.onnx", providers=["CPUExecutionProvider"])
name = sess.get_inputs()[0].name
batch = np.stack([x_val[i] for i in range(20)]).astype("float32")      # exactly what you fed Keras during evaluation
keras_out = model.predict(batch, verbose=0)
onnx_out = sess.run(None, {name: batch})[0]
print(np.abs(keras_out - onnx_out).max())                              # should be around 1e-4 or smaller
```
If the difference is large, the conversion is wrong; do not deploy it.

## Step 4. Put the file where the backend can find it

1. Upload `stage1_5_efficientnet_v1.onnx` to the Hugging Face repo `heavidevi/BreastCancerProject`.
2. Compute its checksum: `sha256sum stage1_5_efficientnet_v1.onnx` (Windows: `certutil -hashfile file SHA256`).
3. Edit `models/model_config.json`, `"stage1_5"` section: set `"hf_url"` to the file's `resolve` URL, `"sha256"` to the checksum, and the answers from Step 1.
4. Start the backend, open `/api/health`: `models_loaded.stage1_5` must be `true`.
5. Run the Postman request "Stage 1.5 - upload mammogram image" with a **real** mammogram and compare the probability with the notebook's prediction for the same image.

## If the export does not work

- Run the whole backend on a laptop for the demo and viva (Keras can then be loaded directly, which needs a small code change; ask for it).
- A paid host with 2 GB or more of RAM (Render's Standard instance is listed with 2 GB in its documentation).
- Hugging Face Spaces: the Hub documentation I read says Docker and Gradio Spaces need a paid plan for personal accounts, although some community pages describe free ones. Check their current terms before relying on it.
- Skip Stage 1.5 in the live site and describe it as "trained, validated in the notebook, not deployed". The API already answers 503 for it and `/api/health` reports it.

## Known limits of this route

- This model was trained on full mammogram images. Upload a full mammogram, not a cropped lesion. (confirmed by Hunza from the training code).
- No Grad-CAM image yet (`gradcam_image` is `null`).
- The Stage 1.5 threshold is the validation value 0.20543016. At it, specificity is 0.178: 227 of 276 benign validation images are still flagged, so this step removes few benign cases. Report that plainly.
- 16-bit image files are rejected (export an 8-bit JPEG or PNG, like the training files).
