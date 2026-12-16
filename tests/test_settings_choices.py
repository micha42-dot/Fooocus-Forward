import unittest

from modules import flags, model_families


class SettingsChoices(unittest.TestCase):
    def test_performance_labels_are_plain_and_keep_backend_values(self):
        self.assertEqual([value for _, value in flags.performance_selections], flags.Performance.values())
        for label, value in flags.performance_selections:
            self.assertNotIn('<', label)
            self.assertIn(f'{flags.Performance(value).steps()} steps', label)
            self.assertEqual(label.endswith('*'), flags.Performance.has_restricted_features(value))

    def test_resolution_order_keeps_values_and_order_within_each_group(self):
        for ratios in (flags.sdxl_aspect_ratios, flags.sd15_aspect_ratios,
                       ['512*512', '640*1024', '960*512', '768*768', '768*512']):
            with self.subTest(ratios=ratios):
                values = [ratio.replace('*', '×') + ' <span>legacy ratio</span>' for ratio in ratios]
                choices = model_families.resolution_choices(values)
                groups = [[], [], []]
                for ratio, value in zip(ratios, values):
                    width, height = map(int, ratio.split('*'))
                    groups[2 if width == height else int(height > width)].append(value)
                self.assertEqual([value for _, value in choices], sum(groups, []))
                for label, value in choices:
                    self.assertNotIn('<', label)
                    self.assertEqual(label.split()[0], value.split()[0])
        self.assertEqual(choices[0][0], '960×512 · 15:8')
        self.assertEqual(choices[-1][0], '768×768 · 1:1')
