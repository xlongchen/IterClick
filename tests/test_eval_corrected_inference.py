import unittest
import numpy as np
from evaluation.click_baseline_corrected_inference import guarded_merge


class GuardContracts(unittest.TestCase):
    def test_unchanged_empty_and_full_do_not_toggle_entire_image(self):
        for value in [False, True]:
            before = np.full((8, 8), value, bool)
            def invalid_call(*args):
                self.fail('Unchanged click must not enter the component merger')
            after = guarded_merge(invalid_call, before.copy(), before, 2, 3)
            np.testing.assert_array_equal(after, before)
            self.assertFalse(np.shares_memory(after, before))

    def test_changes_elsewhere_do_not_select_label_zero(self):
        before = np.zeros((8, 8), bool); before[0, 0] = True
        after = before.copy(); after[5:, 5:] = True
        result = guarded_merge(lambda *args: self.fail('Selected background label'), after, before, 2, 2)
        np.testing.assert_array_equal(result, before)

    def test_changed_positive_and_negative_use_original_exactly(self):
        for value in [False, True]:
            before = np.full((8, 8), value, bool)
            after = before.copy(); after[2:4, 3:5] = not value
            calls = []
            def original(a, b, y, x):
                calls.append((a is after, b is before, y, x))
                return after.copy()
            actual = guarded_merge(original, after, before, 2, 3)
            self.assertEqual(calls, [(True, True, 2, 3)])
            np.testing.assert_array_equal(actual, after)
            self.assertEqual(bool(before[2, 3]), value)


if __name__ == '__main__':
    unittest.main()
