//! Python's `random` generator, so that seeded separation shifts match earlier versions.
pub struct PythonRandom {
    state: [u32; 624],
    at: usize,
}

impl PythonRandom {
    /// `random.seed(value)` for an integer below 2**32.
    pub fn new(seed: u32) -> Self {
        let mut s = [0u32; 624];
        s[0] = 19650218;
        for i in 1..624 {
            s[i] = 1812433253u32.wrapping_mul(s[i - 1] ^ s[i - 1] >> 30).wrapping_add(i as u32);
        }
        let mut i = 1;
        for _ in 0..624 {
            s[i] = (s[i] ^ (s[i - 1] ^ s[i - 1] >> 30).wrapping_mul(1664525)).wrapping_add(seed);
            i += 1;
            if i == 624 {
                s[0] = s[623];
                i = 1;
            }
        }
        for _ in 0..623 {
            s[i] = (s[i] ^ (s[i - 1] ^ s[i - 1] >> 30).wrapping_mul(1566083941)).wrapping_sub(i as u32);
            i += 1;
            if i == 624 {
                s[0] = s[623];
                i = 1;
            }
        }
        s[0] = 0x8000_0000;
        Self { state: s, at: 624 }
    }

    fn next(&mut self) -> u32 {
        if self.at == 624 {
            for i in 0..624 {
                let y = self.state[i] & 0x8000_0000 | self.state[(i + 1) % 624] & 0x7fff_ffff;
                self.state[i] = self.state[(i + 397) % 624] ^ y >> 1 ^ if y & 1 == 1 { 0x9908_b0df } else { 0 };
            }
            self.at = 0;
        }
        let mut y = self.state[self.at];
        self.at += 1;
        y ^= y >> 11;
        y ^= y << 7 & 0x9d2c_5680;
        y ^= y << 15 & 0xefc6_0000;
        y ^ y >> 18
    }

    /// `random.random()`: from 0 to below 1.
    pub fn uniform(&mut self) -> f64 {
        let (a, b) = (self.next() >> 5, self.next() >> 6);
        (a as f64 * 67108864. + b as f64) / 9007199254740992.
    }

    /// `random.randrange(limit)`.
    pub fn below(&mut self, limit: u32) -> u32 {
        let bits = 32 - limit.leading_zeros();
        loop {
            let value = self.next() >> (32 - bits);
            if value < limit {
                return value;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn matches_cpython() {
        // random.seed(0); [random.randint(0, 22050) for _ in range(5)] + [random.randrange(1), random.randint(0, 22050)]
        let mut random = super::PythonRandom::new(0);
        let mut values: Vec<u32> = (0..5).map(|_| random.below(22051)).collect();
        values.push(random.below(1));
        values.push(random.below(22051));
        assert_eq!(values, include!("mt19937_expected.in"));
    }
}
