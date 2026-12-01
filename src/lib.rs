use std::ops::{Index, IndexMut};

pub mod core_mat_ops;
pub mod maths_mat;

#[derive(Clone)]
pub struct Matrix<T> {
    data: Box<[T]>,
    width: usize,
    height: usize,
}

impl<T> Index<[usize; 2]> for Matrix<T> {
    type Output = T;
    fn index(&self, index: [usize; 2]) -> &Self::Output {
        debug_assert!(
            index[1] < self.width,
            "The x coordinate has overflowed the bounds of the matrix"
        );
        debug_assert!(
            index[0] < self.height,
            "The y coordinate has overflowed the bounds of the matrix"
        );

        &self.data[index[0] * self.width + index[1]]
    }
}

impl<T> IndexMut<[usize; 2]> for Matrix<T> {
    fn index_mut(&mut self, index: [usize; 2]) -> &mut Self::Output {
        debug_assert!(
            index[1] < self.width,
            "The x coordinate has overflowed the bounds of the matrix"
        );
        debug_assert!(
            index[0] < self.height,
            "The y coordinate has overflowed the bounds of the matrix"
        );

        &mut self.data[index[0] * self.width + index[1]]
    }
}

impl<T> Default for Matrix<T> {
    fn default() -> Self {
        Matrix {
            data: Box::new([]),
            width: 0,
            height: 0,
        }
    }
}

impl<T> IntoIterator for Matrix<T> {
    type Item = T;
    type IntoIter = std::vec::IntoIter<T>;
    fn into_iter(self) -> Self::IntoIter {
        self.data.into_iter()
    }
}
