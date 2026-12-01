use super::Matrix;
use std::ops;
use std::{
    fmt::{self, Display, Formatter},
    iter, mem,
    slice::{ChunksExact, ChunksExactMut, Iter, IterMut},
};

impl<T> Matrix<T> {
    #[inline]
    pub fn size(&self) -> usize {
        self.data.len()
    }

    #[inline]
    pub fn width(&self) -> usize {
        self.width
    }

    #[inline]
    pub fn height(&self) -> usize {
        self.height
    }

    #[inline]
    pub fn flat_slice(&self) -> &[T] {
        &self.data
    }

    #[inline]
    pub fn flat_slice_mut(&mut self) -> &mut [T] {
        &mut self.data
    }

    #[inline]
    pub fn swap_dims(&mut self) {
        (self.height, self.width) = (self.width, self.height);
    }

    #[inline]
    pub fn new_from_dims<U: Clone>(&self, default: U) -> Matrix<U> {
        Matrix::new(self.width, self.height, default)
    }

    #[inline]
    pub fn new_def_from_dims<U: Default>(&self) -> Matrix<U> {
        Matrix::new_def(self.width, self.height)
    }

    #[inline]
    pub fn into_box(self) -> Box<[T]> {
        self.data
    }

    #[inline]
    pub fn from_box(data: Box<[T]>, width: usize, height: usize) -> Option<Self> {
        (data.len() == width * height).then(|| Matrix {
            data,
            width,
            height,
        })
    }

    #[inline]
    pub fn from_vec(data: Vec<T>, width: usize, height: usize) -> Option<Self> {
        Self::from_box(data.into_boxed_slice(), width, height)
    }

    #[inline]
    pub fn check_bounds(&self, key: [usize; 2]) -> bool {
        key[0] < self.height && key[1] < self.width
    }

    #[inline]
    pub fn index_direct(&self, i: usize) -> &T {
        &self.data[i]
    }

    #[inline]
    pub fn index_mut_direct(&mut self, i: usize) -> &mut T {
        &mut self.data[i]
    }

    #[inline]
    pub fn write(&mut self, key: [usize; 2], value: T) {
        self[key] = value;
    }

    #[inline]
    pub fn get_row(&self, row_index: usize) -> &[T] {
        let offset = row_index * self.width;
        &self.data[offset..offset + self.width]
    }

    #[inline]
    pub fn get_column(&self, column_index: usize) -> Box<[&T]> {
        self.get_column_i(column_index).collect()
    }

    #[inline]
    pub fn get_column_i(&self, column_index: usize) -> impl Iterator<Item = &T> {
        self.data.iter().skip(column_index).step_by(self.width)
    }

    #[inline]
    pub fn get_row_mut(&mut self, row_index: usize) -> &mut [T] {
        let offset = row_index * self.width;
        &mut self.data[offset..offset + self.width]
    }

    #[inline]
    pub fn get_column_mut(&mut self, column_index: usize) -> Box<[&mut T]> {
        self.get_column_mut_i(column_index).collect()
    }

    #[inline]
    pub fn get_column_mut_i(&mut self, column_index: usize) -> impl Iterator<Item = &mut T> {
        self.data.iter_mut().skip(column_index).step_by(self.width)
    }

    #[inline]
    pub fn swap_rows(&mut self, a_row: usize, b_row: usize) {
        if a_row == b_row {
            return;
        }

        let (b_slice, a_slice) = (a_row.min(b_row) * self.width, a_row.max(b_row) * self.width);

        let (left, right) = self.data.split_at_mut(a_slice);

        left[b_slice..b_slice + self.width].swap_with_slice(&mut right[..self.width]);
    }

    #[inline]
    pub fn swap_columns(&mut self, a_col: usize, b_col: usize) {
        if a_col == b_col {
            return;
        }

        for row in self.iter_mut_rows() {
            row.swap(a_col, b_col);
        }
    }

    #[inline]
    pub fn iter(&self) -> Iter<'_, T> {
        self.data.iter()
    }

    #[inline]
    pub fn iter_mut(&mut self) -> IterMut<'_, T> {
        self.data.iter_mut()
    }

    #[inline]
    pub fn iter_rows(&self) -> ChunksExact<'_, T> {
        self.data.chunks_exact(self.width)
    }

    #[inline]
    pub fn iter_mut_rows(&mut self) -> ChunksExactMut<'_, T> {
        self.data.chunks_exact_mut(self.width)
    }

    #[inline]
    pub fn add_below(&mut self, other: Matrix<T>) {
        assert_eq!(self.width, other.width, "Widths do not match");

        self.height += other.height;
        let mut v = mem::take(&mut self.data).into_vec();
        v.extend(other);
        self.data = v.into_boxed_slice();
    }
}

impl<T> Matrix<T>
where
    T: Copy,
{
    #[inline]
    pub fn copy_to_row(&mut self, row_index: usize, src: &[T]) {
        self.get_row_mut(row_index).copy_from_slice(src);
    }

    #[inline]
    pub fn copy_to_column(&mut self, column_index: usize, src: &[T]) {
        self.get_column_mut_i(column_index)
            .zip(src)
            .for_each(|(elem, &ex)| *elem = ex)
    }

    #[inline]
    pub fn copy_row_within(&mut self, src_row: usize, dst_row: usize) {
        let src_offset = src_row * self.width;
        let dst_offset = dst_row * self.width;
        self.data
            .copy_within(src_offset..src_offset + self.width, dst_offset);
    }

    #[inline]
    pub fn copy_column_within(&mut self, src_col: usize, dst_col: usize) {
        for row in self.iter_mut_rows() {
            row[dst_col] = row[src_col];
        }
    }
}

impl<T> Matrix<T>
where
    T: Clone,
{
    #[inline]
    pub fn new(width: usize, height: usize, default: T) -> Self {
        let data = vec![default; width.checked_mul(height).unwrap()].into_boxed_slice();
        Matrix {
            data,
            width,
            height,
        }
    }

    #[inline]
    pub fn write_all_row(&mut self, row_index: usize, data: T) {
        let offset = row_index * self.width;
        self.data[offset..offset + self.width].fill(data);
    }

    #[inline]
    pub fn write_all_column(&mut self, column_index: usize, data: T) {
        self.data
            .iter_mut()
            .skip(column_index)
            .step_by(self.width)
            .for_each(|cell| cell.clone_from(&data));
    }

    #[inline]
    pub fn clone_to_row(&mut self, row_index: usize, src: &[T]) {
        self.get_row_mut(row_index).clone_from_slice(src);
    }

    #[inline]
    pub fn clone_to_column(&mut self, column_index: usize, src: &[T]) {
        self.get_column_mut_i(column_index)
            .zip(src)
            .for_each(|(elem, ex)| elem.clone_from(ex))
    }

    #[inline]
    pub fn clone_row_within(&mut self, src_row: usize, dst_row: usize) {
        if src_row == dst_row {
            return;
        }

        let src_offset = src_row * self.width;
        let dst_offset = dst_row * self.width;

        let pivot = src_offset.max(dst_offset);
        let (left, right) = self.data.split_at_mut(pivot);
        let (dst, src) = if pivot == dst_offset {
            (
                &mut right[..self.width],
                &left[src_offset..src_offset + self.width],
            )
        } else {
            (
                &mut left[dst_offset..dst_offset + self.width],
                &right[..self.width],
            )
        };

        dst.clone_from_slice(src);
    }

    #[inline]
    pub fn clone_column_within(&mut self, src_col: usize, dst_col: usize) {
        for row in self.iter_mut_rows() {
            row[dst_col] = row[src_col].clone();
        }
    }
}

impl<T> Matrix<T>
where
    T: Default,
{
    pub fn new_def(width: usize, height: usize) -> Self {
        let size = width.checked_mul(height).expect("size overflow");
        let data = iter::repeat_with(T::default).take(size).collect();
        Matrix {
            data,
            width,
            height,
        }
    }
}

impl Matrix<char> {
    #[inline]
    pub fn from_string_grid(grid: String) -> Self {
        Self::from_str_grid(&grid)
    }

    #[inline]
    pub fn from_str_grid(grid: &str) -> Self {
        let mut lines = grid.lines().peekable();
        let width = lines.peek().unwrap().chars().count();
        if width == 0 {
            return Matrix::default();
        }
        let data: Box<[char]> = lines
            .flat_map(|e| e.chars().chain(iter::once(' ').cycle()).take(width))
            .collect();
        let height = data.len() / width;

        Matrix {
            data,
            width,
            height,
        }
    }
}

impl Matrix<u8> {
    /// Assumes no carriage returns
    #[inline]
    pub fn from_ascii_slice(bytes: &[u8]) -> Option<Self> {
        let mut it = bytes
            .strip_suffix(&[b'\n'])
            .unwrap_or(bytes)
            .split(|&b| b == b'\n');
        let mut f_l = it.next().unwrap().to_vec();
        let width = f_l.len();
        if width == 0 {
            return Some(Matrix::default());
        }
        let mut height = 1;
        for row in it {
            if row.len() != width {
                return None;
            }
            f_l.extend_from_slice(row);
            height += 1;
        }

        Some(Matrix {
            data: f_l.into_boxed_slice(),
            width,
            height,
        })
    }
}

impl<T> Matrix<T>
where
    T: ops::AddAssign + Copy,
{
    pub fn add_scal_all(&mut self, rhs: T) {
        for elem in self.iter_mut() {
            *elem += rhs;
        }
    }

    pub fn add_scal_row(&mut self, rhs: T, row_index: usize) {
        for elem in self.get_row_mut(row_index) {
            *elem += rhs;
        }
    }

    pub fn add_scal_col(&mut self, rhs: T, column_index: usize) {
        for elem in self.get_column_mut_i(column_index) {
            *elem += rhs;
        }
    }

    pub fn add_row(&mut self, row_index: usize, rhs: impl Iterator<Item = T>) {
        self.get_row_mut(row_index)
            .into_iter()
            .zip(rhs)
            .for_each(|(l, r)| *l += r);
    }

    pub fn add_col(&mut self, col_index: usize, rhs: impl Iterator<Item = T>) {
        self.get_column_mut_i(col_index)
            .zip(rhs)
            .for_each(|(l, r)| *l += r);
    }
}

impl<T> Matrix<T>
where
    T: ops::SubAssign + Copy,
{
    pub fn sub_scal_all(&mut self, rhs: T) {
        for elem in self.iter_mut() {
            *elem -= rhs;
        }
    }

    pub fn sub_scal_row(&mut self, rhs: T, row_index: usize) {
        for elem in self.get_row_mut(row_index) {
            *elem -= rhs;
        }
    }

    pub fn sub_scal_col(&mut self, rhs: T, column_index: usize) {
        for elem in self.get_column_mut_i(column_index) {
            *elem -= rhs;
        }
    }

    pub fn sub_row(&mut self, row_index: usize, rhs: impl Iterator<Item = T>) {
        self.get_row_mut(row_index)
            .into_iter()
            .zip(rhs)
            .for_each(|(l, r)| *l -= r);
    }

    pub fn sub_col(&mut self, col_index: usize, rhs: impl Iterator<Item = T>) {
        self.get_column_mut_i(col_index)
            .zip(rhs)
            .for_each(|(l, r)| *l -= r);
    }
}

impl<T> Matrix<T>
where
    T: ops::MulAssign + Copy,
{
    pub fn mul_scal_all(&mut self, rhs: T) {
        for elem in self.iter_mut() {
            *elem *= rhs;
        }
    }

    pub fn mul_scal_row(&mut self, rhs: T, row_index: usize) {
        for elem in self.get_row_mut(row_index) {
            *elem *= rhs;
        }
    }

    pub fn mul_scal_col(&mut self, rhs: T, column_index: usize) {
        for elem in self.get_column_mut_i(column_index) {
            *elem *= rhs;
        }
    }

    pub fn mul_row(&mut self, row_index: usize, rhs: impl Iterator<Item = T>) {
        self.get_row_mut(row_index)
            .into_iter()
            .zip(rhs)
            .for_each(|(l, r)| *l *= r);
    }

    pub fn mul_col(&mut self, col_index: usize, rhs: impl Iterator<Item = T>) {
        self.get_column_mut_i(col_index)
            .zip(rhs)
            .for_each(|(l, r)| *l *= r);
    }
}

impl<T> Matrix<T>
where
    T: ops::DivAssign + Copy,
{
    pub fn div_scal_all(&mut self, rhs: T) {
        for elem in self.iter_mut() {
            *elem /= rhs;
        }
    }

    pub fn div_scal_row(&mut self, rhs: T, row_index: usize) {
        for elem in self.get_row_mut(row_index) {
            *elem /= rhs;
        }
    }

    pub fn div_scal_col(&mut self, rhs: T, column_index: usize) {
        for elem in self.get_column_mut_i(column_index) {
            *elem /= rhs;
        }
    }

    pub fn div_row(&mut self, row_index: usize, rhs: impl Iterator<Item = T>) {
        self.get_row_mut(row_index)
            .into_iter()
            .zip(rhs)
            .for_each(|(l, r)| *l /= r);
    }

    pub fn div_col(&mut self, col_index: usize, rhs: impl Iterator<Item = T>) {
        self.get_column_mut_i(col_index)
            .zip(rhs)
            .for_each(|(l, r)| *l /= r);
    }
}

impl<T> Display for Matrix<T>
where
    T: ToString,
{
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        for line in self.data.chunks_exact(self.width) {
            let line = line
                .into_iter()
                .map(T::to_string)
                .reduce(|acc, g| acc + "," + &g)
                .unwrap();
            writeln!(f, "|{}|", line)?;
        }
        Ok(())
    }
}

impl<T> fmt::Debug for Matrix<T>
where
    Matrix<T>: Display,
{
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        writeln!(
            f,
            "\n{}\nwidth: {}\nheight: {}",
            self.to_string(),
            self.width,
            self.height
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_copy_swap_test() {
        let mut a: Matrix<u32> = Matrix::new_def(5, 5);
        a.copy_to_row(1, &[2, 6, 9, 3, 5]);
        assert_eq!(a.get_row(0), &[0, 0, 0, 0, 0]);
        assert_eq!(a.get_row(1), &[2, 6, 9, 3, 5]);
        assert_eq!(a.get_column(3), Box::new([&0u32, &3, &0, &0, &0]) as _);

        a.copy_to_column(4, &[5, 6, 9, 3, 8]);
        a.swap_columns(4, 2);
        assert_eq!(a.get_row(1), &[2, 6, 6, 3, 9]);
        assert_eq!(a.get_row(0), &[0, 0, 5, 0, 0]);
    }
}
