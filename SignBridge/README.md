# SignBridge

An English-only Streamlit prototype for 28 isolated Pakistan Sign Language signs. It does not parse sentences or provide clinical interpretation. Use Hello, Goodbye, Water, Bring, Both, Well done, Door, Bicycle, Thank you, Excuse me, Good morning, Have a good day, I have a complaint, Don't touch, We, All, Mine, Absolutely, Mobile phone, ATM, Bed, Garden, Umbrella, Tissue paper, Toothbrush, Toothpaste, Shower and Shampoo. Verify the suggestion before confirming. Unknown movements can score highly.

## Paired evaluation on 597 recordings

Both versions scored the same 597 test sequences. The previous CNN got 508 right (85.1%). The updated CNN got 590 right (98.8%). Mobile phone rose from 0/18 to 18/18 and Garden from 6/17 to 16/17. Fourteen labels improved and fourteen tied. Toothbrush was the weakest at 13/17. With the validation-selected 80% cutoff the updated model accepted 581, including one error, and withheld 16. All 18 Mobile phone examples passed the cutoff. Garden had 13 correct acceptances and four abstentions. These are single-window scores before live smoothing.

The earlier 85.7% figure referred to a different 554-recording test. V2 webcam_data contains those same 554 usable recordings, as confirmed by matching their full coordinates. Training now includes some of those recordings. Do not compare the new model against the old score on all 554 or treat the test as signer-independent. The paired set contains 278 reserved V2 webcam sequences (234 to 273 correct) and 319 new V2 mobile sequences (274 to 317 correct). The latter had not been part of the earlier evaluation. Both sources also contribute separate training examples. No nonempty test frame matched a training or validation frame exactly. Similar repeated takes and unknown signer overlap can inflate accuracy.

See assets/comparison_by_sign.csv for paired counts, assets/predictions.csv for individual decisions and assets/metrics.json for the three-model comparison. assets/previous.npz is the frozen original CNN for reproducing the comparison. The app loads only model.npz.

## Windows quick start

Use **64-bit Python 3.12** and PowerShell in this directory. Keep the whole assets folder. Training and data downloads are unnecessary for the demo.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py --server.address localhost
```

Open http://localhost:8501 on the same computer. Use F11 to present. If native DLL loading fails on Windows, check the Microsoft Visual C++ x64 redistributable. Keep PyArrow pinned because newer releases can require NumPy 2 while this MediaPipe build needs NumPy 1. Community Cloud also needs the Linux system packages in packages.txt. Python 3.12 Linux x86-64 binary dependencies were resolved.

## Demonstration

1. In Sign Lookup enter Water and review the recorded hand trace. The dictionary link opens a third-party site. No video from that site is bundled. Use the reference for body position. The trace alone cannot convey facial grammar or speed.
2. Select Live Translator, choose a camera and press START. Allow permission. Frame your torso and hands in good light. Use one complete movement across 60 **processed** frames, then hold the final pose briefly. The window advances four frames. Consecutive winners must agree. Three scores at most are averaged. A confirmed candidate holds for four seconds. Timing depends on the CPU and network. Reset clears recognition. STOP releases the camera. Stop before changing devices or views.
3. Choose Confirm word, edit the message and click outside the editor before copying or speaking. A local English voice and clipboard permission depend on the browser. If blocked, select the text and copy manually. Clear history between visitors.
4. When a live connection fails, use Video replay. Upload one consenting signer's short MP4, MOV or WebM, 12–360 frames, maximum 10 seconds and 24 MB. The decoder samples 60 evenly spaced indices and rejects sparse tracks. Keep the clip upright. Alternatively run a labeled training example through Landmark replay. Never describe either replay as live or independent evidence.
5. For an offline exhibition, preinstall everything on the laptop, launch on localhost and rehearse on that machine. STUN depends on network access. The bundled landmark replay, charts and recorded traces require no internet. External dictionary pages require internet.

## GitHub and Community Cloud

When authorized, create a repository whose root is **only this directory**. Exclude local datasets, environment, uploads, credentials and private coursework. Include hidden .streamlit/config.toml and committed assets. In [Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy), create an app from that repo and branch, set streamlit_app.py as the entry point, select Python 3.12 in Advanced settings, then deploy. No API keys are needed for ordinary STUN.

Use HTTPS on remote devices. If camera permission works but ICE cannot connect on campus Wi-Fi, try another network or a TURN relay you administer. Put this structure in Streamlit Secrets, never in Git.

```toml
[turn]
urls = ["turns:relay.example.org:5349?transport=tcp"]
username = "replace-with-short-lived-username"
credential = "replace-with-short-lived-credential"
```

Replace all example values. ICE credentials reach the browser. Limit lifetime and relay usage. See the [WebRTC deployment guide](https://whitphx.github.io/streamlit-webrtc/deployment/). The browser sends video to the Python server while streaming, with no microphone. STUN handles connection discovery. TURN may relay encrypted traffic. The application keeps transient frames and uploaded clips in memory and does not write camera recordings. Remove uploads and close the session after use. The hosted app operator controls the server.

After deployment test Android Chrome and iPhone Safari in portrait. Deny and restore permission, start, stop, switch front/rear where supported, verify hand overlays and all 28 signs with different signers, try no hands and unrelated movements, check simultaneous sessions, confirmation, editing, clipboard, local voice, file replay and reconnection on both Wi-Fi and cellular. Record wrong acceptances, misses and time to confirmation. Repeat on the exhibition network.

## Offline reproduction

In a fresh working copy install requirements-train.txt instead of requirements.txt. Run the following only to reproduce the experiment. The scripts overwrite local artifacts. Keep the mobile test sealed when developing new variants.

```powershell
.\.venv\Scripts\python.exe dataset.py
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe charts.py
.\.venv\Scripts\python.exe -m unittest -v
```

From the extracted bundle, run `python dataset.py ../dataset/v2.zip` instead of downloading. Alternatively copy dataset/data.npz to the app folder and skip preprocessing. The V2 loader checks the pinned SHA-256 and groups the 60 numbered frame files under source, label and sample ID. Each frame has left then right hand landmarks, 21 x/y/z triples per hand. Absent hands use zeros. OpenCV converts unmirrored BGR frames to RGB before Holistic with detection and tracking thresholds of 0.4. The shared feature transform uses normalized x and y, omitting depth. At least 36 frames must show a hand. Of 2,956 candidates, 144 were sparse and one invalid. No exact duplicate sequences were found.

protocol.py assigns entire recordings by numeric ID within each label. The ranges below are inclusive.

| Source | Training | Validation | Test |
|---|---|---|---|
| laptop_data | 0–39 | 40–49 | none |
| webcam_data | 0–7 | 8–9 | 10–19 |
| mobile_data | 0–19 | 20–23 | 24 onward |

There are 1,791 training, 423 validation and 597 test sequences. Only original training examples determine the scaler. One additional variant of each training example shifts time, speed, framing, scale and angle coherently over a recording while preserving missing hands. All models use these same training cases. Seed 17. Validation macro F1 selects the model, favoring CNN on ties. Validation utility rewards a correct acceptance by one point and penalizes an incorrect acceptance by four. The 80% cutoff is an operating rule on known words, not a calibrated probability of correctness. Keras/JAX trains the CNN and NumPy evaluates its exported weights. Validation checks agreement before test evaluation.

## Attribution and changes

[Dynamic Word Level Pakistan Sign Language Dataset](https://huggingface.co/datasets/mohibkhansherwani/DynamicWordLevelPakistanSignLanguageDataset), Mohib Ullah Khan Sherwani and the SignSpeak team, COMSATS University Islamabad, Abbottabad Campus. Apache 2.0, see DATA-LICENSE.txt. PakistanSignLanguageDatasetV2.zip at revision 1ba8b9fc58ad01431e50031fe3fe31e4d01f689d. [Extraction code](https://github.com/MohibUllahKhanSherwani/SignSpeak_FYP/tree/main/ml-pipeline/ml_pipeline_data_collection). SignBridge selected and filtered sequences, converted precision, derived features and trained a model. The gallery renders 28 recorded training sequences in 2D. Source IDs are shown in the app. FESF [PSL Dictionary](https://psl.org.pk/dictionary) pages are linked using the creators’ word list. Rights to external material remain with the respective owners.
