import json
import unittest

import schema66_lock as lock


class Inputs(unittest.TestCase):
    def test_equal(self):
        index, data = lock.source.render()
        self.assertEqual(len(set(index)), 120)
        self.assertEqual(index, sorted(index))
        for k, src in lock.source.original.render().items():
            self.assertEqual(lock.digest(data[k]), lock.source.PINS[k])
            rows = src.splitlines()
            for i, raw in zip(index, data[k].splitlines(), strict=True):
                body = json.loads(raw)
                schema = body.pop("output_config")["format"]["schema"]
                self.assertEqual(schema, lock.source.original.local.SCHEMA)
                self.assertEqual(list(schema["properties"]), schema["required"])
                self.assertEqual(json.loads(rows[i]), body)
                self.assertLessEqual(len(raw)+513, lock.RESERVE)

    def test_reject_unbilled(self):
        counters = dict(input_tokens=5120, output_tokens=128, cache_creation_input_tokens=0,
                        cache_read_input_tokens=0)
        for d in (dict(input_tokens=5121), dict(output_tokens=-1), dict(output_tokens=True),
                  dict(extra=1), dict(cache_read_input_tokens=1), dict(cache_creation_input_tokens=1),
                  dict(server_tool_use={"web_search_requests":1}), dict(iterations=[{}]),
                  dict(inference_geo="us"), dict(speed="fast"), dict(service_tier="priority")):
            with self.assertRaises(ValueError):
                lock.usage({**counters, **d})
        self.assertEqual(lock.usage(dict(counters, service_tier="standard",
                        output_tokens_details=dict(thinking_tokens=0))), counters)


if __name__ == "__main__":
    unittest.main()
