# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

import unittest

from datasketches import PyStringsSerDe
from datasketches import ebpps_sketch, frequent_items_sketch, frequent_items_error_type
from datasketches import kll_items_sketch, var_opt_sketch


class SerDeTest(unittest.TestCase):
    def test_long_string_round_trip(self):
        serde = PyStringsSerDe()
        value = 'x' * (1 << 24)
        data = serde.to_bytes(value)
        decoded, consumed = serde.from_bytes(data, 0)
        self.assertEqual(consumed, len(data))
        self.assertEqual(decoded, value)

    def test_truncated_string(self):
        serde = PyStringsSerDe()
        first = serde.to_bytes('first')
        second = serde.to_bytes('second')
        for tail in (second[:3], second[:-1]):
            with self.subTest(tail=tail), self.assertRaises(IndexError):
                serde.from_bytes(first + tail, len(first))

    def test_string_encoding(self):
        serde = PyStringsSerDe()
        cases = {
            '': b'\x00\x00\x00\x00',
            'cafe': b'\x04\x00\x00\x00cafe',
            'a\0b': b'\x03\x00\x00\x00a\x00b',
            'caf\u00e9': b'\x05\x00\x00\x00caf\xc3\xa9',
            '\u65e5\u672c': b'\x06\x00\x00\x00\xe6\x97\xa5\xe6\x9c\xac',
            '\U0001f600': b'\x04\x00\x00\x00\xf0\x9f\x98\x80',
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(serde.to_bytes(value), expected)
                self.assertEqual(serde.get_size(value), len(expected))
                self.assertEqual(serde.from_bytes(expected, 0), (value, len(expected)))

    def test_non_ascii_strings_in_sketches(self):
        # each entry is (empty sketch, function returning the strings it holds)
        sketches = [
            (kll_items_sketch(20), lambda sk: [item for item, _ in sk]),
            (frequent_items_sketch(5), lambda sk: [
                row[0] for row in sk.get_frequent_items(
                    frequent_items_error_type.NO_FALSE_NEGATIVES)]),
            (var_opt_sketch(10), lambda sk: [item for item, _ in sk]),
            (ebpps_sketch(10), lambda sk: list(sk)),
        ]
        serde = PyStringsSerDe()
        values = ['', 'cafe', 'caf\u00e9', '\u65e5\u672c', '\U0001f600']
        for sketch, get_items in sketches:
            with self.subTest(sketch=type(sketch).__name__):
                for value in values:
                    if isinstance(sketch, (var_opt_sketch, ebpps_sketch)):
                        sketch.update(value, 1.0)
                    else:
                        sketch.update(value)
                data = sketch.serialize(serde)
                if not isinstance(sketch, kll_items_sketch):
                    self.assertEqual(sketch.get_serialized_size_bytes(serde), len(data))
                restored = type(sketch).deserialize(data, serde)
                self.assertCountEqual(get_items(restored), values)


if __name__ == '__main__':
    unittest.main()
