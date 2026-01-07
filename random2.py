#!/usr/bin/env python3

import random

with open("/tmp/d", "w") as f:
    for _ in range(1000):
        f.write(str(random.randrange(2)))
