use crate::star::{BackgroundStar, Random, Star};

pub struct Galaxy {
    pub stars: Vec<Star>,
    pub background: Vec<BackgroundStar>,
    pub distant_stars: Vec<Star>,
}

impl Galaxy {
    pub fn new(width: usize, height: usize) -> Self {
        let mut random = Random::new(0x1995_cafe);
        let stars = (0..300000).map(|_| Star::random(&mut random)).collect();
        let background = (0..12000)
            .map(|_| BackgroundStar::random(&mut random, width, height))
            .collect();
        let mut distant_random = Random::new(0x1995_beef);
        let distant_stars = (0..18000).map(|_| Star::random(&mut distant_random)).collect();
        Self { stars, background, distant_stars }
    }
}
