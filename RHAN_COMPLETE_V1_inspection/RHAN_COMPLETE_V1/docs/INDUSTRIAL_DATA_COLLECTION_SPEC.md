# Industrial inspection data: what the application team should collect

RHAN decides from several views of one object and records every piece of evidence. To test it on an industrial part the team needs data shaped like the CO3D development data, plus the things CO3D does not give us. This is a specification for collection; nothing in this repository has been run on such data.

## 1. Unit of data: a sequence
One sequence = one physical part, imaged from many viewpoints around it, in one session.
- 40-100 frames per sequence, camera moving around the part (an orbit, or a handheld sweep) with overlapping views; fixed focus and exposure within a sequence.
- Record the camera intrinsics (or a calibration file) once per camera setup. If you can, record poses (a turntable angle, a robot pose, or run COLMAP afterwards); the replay viewer and the view-planning stages use them.
- Resolution at least 1280x720, sharp (no motion blur), part fills 30-70% of the frame.

## 2. Labels
- `class_id` per sequence from a fixed, written list of part types (the closed space), plus `defect_status` per sequence if inspecting for defects: `ok`, a named defect type, or `unknown`.
- Labels are assigned by a person who is NOT the person who chose the views, and the rule used is written down. Disagreements are kept, not averaged away.
- At least 30 sequences per class; 10 classes is a practical start. More classes with fewer sequences is worse than fewer with more.

## 3. Held-out parts (needed to test the unseen-part rule)
Collect 3-5 part types that are deliberately NOT in the class list: similar-looking and clearly different ones. They are never used for training or calibration. This is what stage S10 / gate G11 needs; without it the system cannot be tested on "parts it does not know".

## 4. Variation to include on purpose
Different lighting (at least 3 setups), backgrounds (clean bench and cluttered), part orientation on the bench, partial occlusion by a fixture or a hand, and a few deliberately bad sequences (blur, glare). These are where confidence must drop; a collection that is all clean cannot show that.

## 5. Splits (decided BEFORE looking at results)
Split by sequence, never by frame; and by session or day where possible, so no lighting setup appears on both sides. Keep 20% of sequences in a sealed test folder that nobody opens until the final evaluation.

## 6. Files and metadata
`<class>/<sequence_id>/frame_0001.jpg ...`, `sequences.csv` (sequence_id, class_id, defect_status, session, lighting, operator, date), `camera.json`. Keep originals; never edit images. Record who collected, when, and the licence/consent terms (company data may need written permission before it is used for training or shared).

## 7. What this data can and cannot show
It can show whether RHAN's evidence-weighted decisions hold up on your parts and whether it abstains on parts it does not know. It cannot, by itself, validate defect detection of unseen defect types, or an inspection claim for safety-critical use; that needs a separate validation plan with the domain owner.
