
import random
import unittest


class ShuffleBuffer:
    def __init__(self, elem_size, elem_count):
        """
            A shuffle buffer for fixed sized elements.

            Manages 'elem_count' items in a fixed buffer, each item being exactly
            'elem_size' bytes.
        """
        assert elem_size > 0, elem_size
        assert elem_count > 0, elem_count
        self.elem_size = elem_size
        self.elem_count = elem_count
        self.buffer = bytearray(elem_size * elem_count)
        self.used = 0

    def extract(self):
        """
            Return an item from the shuffle buffer.

            If the buffer is empty, returns None
        """
        if self.used < 1:
            return None
        self.used -= 1
        i = self.used
        return self.buffer[i * self.elem_size:(i + 1) * self.elem_size]

    def insert_or_replace(self, item):
        """
            Inserts 'item' into the shuffle buffer, returning
            a random item.

            If the buffer is not yet full, returns None
        """
        assert len(item) == self.elem_size, len(item)
        if self.used > 0:
            i = random.randint(0, self.used - 1)
            old_item = self.buffer[i * self.elem_size:(i + 1) * self.elem_size]
            self.buffer[i * self.elem_size:(i + 1) * self.elem_size] = item
            item = old_item
        if self.used < self.elem_count:
            i = self.used
            self.buffer[i * self.elem_size:(i + 1) * self.elem_size] = item
            self.used += 1
            return None
        return item


class ShuffleBufferTest(unittest.TestCase):
    def test_extract(self):
        sb = ShuffleBuffer(3, 1)
        r = sb.extract()
        assert r == None, r
        r = sb.insert_or_replace(b'111')
        assert r == None, r
        r = sb.extract()
        assert r == b'111', r
        r = sb.extract()
        assert r == None, r

    def test_wrong_size(self):
        sb = ShuffleBuffer(3, 1)
        try:
            sb.insert_or_replace(b'1')
            assert False
        except:
            pass

    def test_insert_or_replace(self):
        n = 10
        items = [bytes([x, x, x]) for x in range(n)]
        sb = ShuffleBuffer(elem_size=3, elem_count=2)
        out = []
        for i in items:
            r = sb.insert_or_replace(i)
            if not r is None:
                out.append(r)
        assert len(out) == n - 2, len(out)
        out.append(sb.extract())
        out.append(sb.extract())
        assert sorted(items) == sorted(out), (items, out)
        r = sb.extract()
        assert r is None, r


if __name__ == '__main__':
    unittest.main()
