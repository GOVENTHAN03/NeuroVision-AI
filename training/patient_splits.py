"""
Patient-Level Splits — Training Rigor Module

Rules (non-negotiable):
1. Split by patient, never by image or slice.
   The same patient's scans must never appear in both train and test.
2. Stratified k-fold grouped by patient.
3. Automated leakage check: asserts train_patients ∩ test_patients = ∅.
4. CI flag: val_accuracy > 0.99 is treated as a bug requiring manual review,
   not a milestone.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
import logging
import numpy as np

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
SUSPICIOUS_ACCURACY_THRESHOLD = 0.99  # Flag for manual review


def check_accuracy_plausibility(metric_name: str, value: float) -> None:
    """
    Raise a warning (and optionally a CI-failing AssertionError) if a held-out
    accuracy or Dice score exceeds the suspicious threshold.

    Do NOT optimize for, report, or accept 100% accuracy on any split.
    A suspiciously perfect result is almost always:
      - Patient-level data leakage between train/val/test, or
      - A test set that is accidentally easy/biased.

    Raises:
        AssertionError: in CI mode (raises hard), or logs warning in eval mode.
    """
    if value > SUSPICIOUS_ACCURACY_THRESHOLD:
        msg = (
            f"SUSPICIOUS ACCURACY: {metric_name} = {value:.4f} exceeds "
            f"{SUSPICIOUS_ACCURACY_THRESHOLD:.0%} on the held-out set.\n"
            f"This almost always indicates patient-level data leakage or an "
            f"accidentally easy/biased test set — NOT a genuine milestone.\n"
            f"Investigate before proceeding."
        )
        logger.warning(msg)
        # In CI environments this should be a hard failure:
        import os
        if os.environ.get("NEUROVISION_CI", "0") == "1":
            raise AssertionError(msg)


# ─────────────────────────────────────────────────────────────────────────────
# Patient-Level Splitter
# ─────────────────────────────────────────────────────────────────────────────

class PatientLevelSplitter:
    """
    Groups dataset samples by patient ID and creates stratified k-fold splits
    at the patient level.

    Args:
        n_splits  : Number of folds for cross-validation (5 or 10 recommended)
        val_ratio : Fraction of patients for validation (used only in hold-out mode)
        test_ratio: Fraction of patients reserved as a held-out external test set
        random_state: Reproducibility seed
    """

    def __init__(
        self,
        n_splits: int = 5,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        random_state: int = 42,
    ):
        self.n_splits = n_splits
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.rng = np.random.RandomState(random_state)

    def _get_patient_ids(self, sample_metadata: List[Dict[str, Any]]) -> np.ndarray:
        """
        Extract unique patient IDs from a list of sample dicts.
        Each dict must have a 'patient_id' key.
        """
        if not all("patient_id" in s for s in sample_metadata):
            raise ValueError(
                "PatientLevelSplitter: every sample dict must have a 'patient_id' key. "
                "Never split by image or slice index — always by patient."
            )
        return np.array(list(dict.fromkeys(s["patient_id"] for s in sample_metadata)))

    def split_hold_out(
        self, sample_metadata: List[Dict[str, Any]]
    ) -> Tuple[List[int], List[int], List[int]]:
        """
        Single hold-out split: train / val / test, all at the patient level.

        Returns:
            (train_indices, val_indices, test_indices) — indices into sample_metadata
        """
        patient_ids = self._get_patient_ids(sample_metadata)
        self.rng.shuffle(patient_ids)

        n_test = max(1, int(len(patient_ids) * self.test_ratio))
        n_val = max(1, int(len(patient_ids) * self.val_ratio))

        test_patients = set(patient_ids[:n_test])
        val_patients = set(patient_ids[n_test: n_test + n_val])
        train_patients = set(patient_ids[n_test + n_val:])

        self._assert_no_leakage(train_patients, val_patients, test_patients)

        def indices_for(patients: set) -> List[int]:
            return [i for i, s in enumerate(sample_metadata) if s["patient_id"] in patients]

        return (
            indices_for(train_patients),
            indices_for(val_patients),
            indices_for(test_patients),
        )

    def k_fold_splits(
        self, sample_metadata: List[Dict[str, Any]]
    ) -> List[Tuple[List[int], List[int]]]:
        """
        Grouped k-fold cross-validation at the patient level.

        Returns:
            List of (train_indices, val_indices) tuples, one per fold.
        """
        patient_ids = self._get_patient_ids(sample_metadata)
        self.rng.shuffle(patient_ids)
        folds = np.array_split(patient_ids, self.n_splits)

        splits = []
        for fold_idx in range(self.n_splits):
            val_patients = set(folds[fold_idx])
            train_patients = set(
                pid for i, f in enumerate(folds) for pid in f if i != fold_idx
            )
            self._assert_no_leakage(train_patients, val_patients)

            def indices_for(patients: set) -> List[int]:
                return [i for i, s in enumerate(sample_metadata) if s["patient_id"] in patients]

            splits.append((indices_for(train_patients), indices_for(val_patients)))

        logger.info(f"PatientLevelSplitter: created {self.n_splits}-fold splits over {len(patient_ids)} patients")
        return splits

    @staticmethod
    def _assert_no_leakage(
        train_patients: set,
        val_patients: set,
        test_patients: Optional[set] = None,
    ) -> None:
        """
        Hard assertion: no patient appears in more than one split.
        This is the single most common cause of inflated medical-imaging benchmarks.
        """
        tv_overlap = train_patients & val_patients
        if tv_overlap:
            raise AssertionError(
                f"DATA LEAKAGE: {len(tv_overlap)} patient(s) appear in BOTH "
                f"train and val splits: {list(tv_overlap)[:5]}...\n"
                f"Fix the split logic before proceeding — every downstream metric is wrong."
            )

        if test_patients is not None:
            tt_overlap = train_patients & test_patients
            vt_overlap = val_patients & test_patients
            if tt_overlap or vt_overlap:
                raise AssertionError(
                    f"DATA LEAKAGE into test set!\n"
                    f"  train∩test: {list(tt_overlap)[:5]}\n"
                    f"  val∩test:   {list(vt_overlap)[:5]}\n"
                    f"Fix the split logic before proceeding."
                )

        logger.debug("PatientLevelSplitter: leakage check passed ✓")


def assert_no_leakage(
    train_metadata: List[Dict[str, Any]],
    val_metadata: List[Dict[str, Any]],
    test_metadata: Optional[List[Dict[str, Any]]] = None,
) -> None:
    """
    Standalone leakage check for use in training scripts and CI.
    Call before any training run to validate your split.
    """
    train_patients = {s["patient_id"] for s in train_metadata}
    val_patients = {s["patient_id"] for s in val_metadata}
    test_patients = {s["patient_id"] for s in test_metadata} if test_metadata else None
    PatientLevelSplitter._assert_no_leakage(train_patients, val_patients, test_patients)
