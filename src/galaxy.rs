use crate::star::{BackgroundStar, Random, Star};

pub struct Galaxy {
    pub stars: Vec<Star>,
    pub background: Vec<BackgroundStar>,
}

impl Galaxy {
    pub fn new(width: usize, height: usize) -> Self {
        let mut random = Random::new(0x1995_cafe);
        let stars = (0..6500).map(|_| Star::random(&mut random)).collect();
        let background = (0..450)
            .map(|_| BackgroundStar::random(&mut random, width, height))
            .collect();
        Self { stars, background }
    }
}
