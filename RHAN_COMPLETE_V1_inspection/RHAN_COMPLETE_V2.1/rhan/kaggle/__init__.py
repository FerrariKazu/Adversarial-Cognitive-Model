"""Running RHAN on Kaggle: the environment, the session clock, the hand-over between sessions, and artifact storage.

Importing this package imports nothing heavy (no torch).  The runnable wrappers live in the top-level ``kaggle/`` directory, which is deliberately NOT a
package (a top-level package named ``kaggle`` would shadow Kaggle's own client library; see IMPLEMENTATION_DECISIONS D-023).
"""
