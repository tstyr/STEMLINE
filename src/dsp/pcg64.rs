//! NumPy's default generator, so that a search tries the same sounds as earlier versions.
pub struct Generator {
    state: u128,
    /// Unused half of the last number.
    half: Option<u32>,
}
impl Generator {
    /// `numpy.random.default_rng(0)`
    pub fn new() -> Self {
        Self { state: 0x1aa1b5345996452d09585eb7a69561e3, half: None }
    }
    fn next(&mut self) -> u32 {
        if let Some(half) = self.half.take() {
            return half;
        }
        self.state = self.state.wrapping_mul(0x2360ed051fc65da44385df649fccf645).wrapping_add(0x418ddadb3af71a82588133bc447873a9);
        let value = ((self.state >> 64) as u64 ^ self.state as u64).rotate_right((self.state >> 122) as u32);
        self.half = Some((value >> 32) as u32);
        value as u32
    }
    /// `integers(limit)`: a number below `limit`.
    pub fn below(&mut self, limit: usize) -> usize {
        let limit = limit as u32;
        if limit <= 1 {
            return 0;
        }
        loop {
            let product = self.next() as u64 * limit as u64;
            if product as u32 >= limit.wrapping_neg() % limit {
                return (product >> 32) as usize;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn numbers_match_numpy() {
        let mut random = super::Generator::new();
        let limits = [5, 1, 3, 32, 7, 7, 1, 2, 9, 100, 4, 4, 4, 1000003, (1 << 31) + 5, (1 << 31) + 5, 6];
        assert_eq!(limits.map(|limit| random.below(limit)), [4, 0, 1, 16, 1, 2, 0, 0, 0, 1, 0, 3, 2, 912758, 1302740411, 1357791202, 3]);
    }
}
