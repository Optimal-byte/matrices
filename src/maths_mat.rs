use super::Matrix;

pub mod simul_solve {
    use super::*;
    use num_traits;
    use std::collections::{HashMap, hash_map};
    use std::{
        fmt::{self, Write},
        mem,
    };

    fn set_var<T>(
        number: &mut String,
        variable: &mut String,
        vars: &mut HashMap<String, usize>,
        eq: &mut Vec<T>,
        f_parse: bool,
    ) -> Option<()>
    where
        T: num_traits::FromPrimitive,
    {
        let conv = if f_parse {
            |txt: &str| {
                T::from_f64(match txt {
                    "" | "+" => 1.0,
                    "-" => -1.0,
                    num_str => num_str.parse::<f64>().ok()?,
                })
            }
        } else {
            |txt: &str| {
                T::from_i64(match txt {
                    "" | "+" => 1,
                    "-" => -1,
                    num_str => num_str.parse::<i64>().ok()?,
                })
            }
        };
        let num = conv(&number)?;

        match vars.entry(mem::take(variable)) {
            hash_map::Entry::Occupied(e) => eq[*e.get()] = num,
            hash_map::Entry::Vacant(e) => {
                e.insert(eq.len());
                eq.push(num);
            }
        }
        number.clear();

        Some(())
    }

    pub fn string_to_aug_coeff_mat<T>(
        inp: String,
        f_parse: bool,
    ) -> Option<(Matrix<T>, HashMap<String, usize>)>
    where
        T: num_traits::FromPrimitive + Default + Copy,
    {
        let mut vars: HashMap<String, usize> = HashMap::new();
        let mut vars_n = 0;
        let mut eqs = Vec::new();
        for equation in inp.lines().map(str::trim) {
            let mut eq = Vec::with_capacity(vars_n);
            eq.resize_with(vars_n, T::default);
            let (lhs, rhs) = equation.split_once("=")?;
            let mut number = String::new();
            let mut variable = String::new();
            for ch in lhs.chars().filter(|c| *c != ' ') {
                match ch {
                    sign @ ('+' | '-') => {
                        set_var(&mut number, &mut variable, &mut vars, &mut eq, f_parse)?;
                        number.push(sign);
                    }
                    num @ ('0'..='9' | '.') => number.push(num),
                    var => variable.push(var),
                }
            }
            set_var(&mut number, &mut variable, &mut vars, &mut eq, f_parse)?;
            vars_n = eq.len();

            let parse_f = if f_parse {
                |s: &str| T::from_f64(s.trim().parse::<f64>().ok()?)
            } else {
                |s: &str| T::from_i64(s.trim().parse::<i64>().ok()?)
            };

            eqs.push((eq, parse_f(rhs)?));
        }

        let mut coeff_mat = Matrix::<T>::new_def(vars_n + 1, eqs.len());
        for (row, equation) in coeff_mat.iter_mut_rows().zip(eqs.into_iter()) {
            row[..equation.0.len()].copy_from_slice(equation.0.as_slice());
            *row.last_mut().unwrap() = equation.1;
        }

        Some((coeff_mat, vars))
    }

    pub fn solve_eqs<T>(mut coeff_mat: Matrix<T>) -> Option<Matrix<T>>
    where
        T: num_traits::Float + num_traits::NumAssign + fmt::Display,
    {
        for var_index in 0..coeff_mat.width - 1 {
            let row_i = find_non_zero_col(&coeff_mat, var_index)?;
            coeff_mat.swap_rows(var_index, row_i);
            let num_a = coeff_mat[[var_index, var_index]];
            if num_a.is_infinite() {
                return None;
            }
            for row in var_index + 1..coeff_mat.height {
                let num_b = coeff_mat[[row, var_index]];
                if num_b.is_infinite() {
                    return None;
                }
                if !num_b.is_zero() {
                    let multi = num_b / num_a;
                    let m_row = coeff_mat
                        .get_row(var_index)
                        .iter()
                        .map(|n| *n * multi)
                        .collect::<Vec<T>>()
                        .into_iter();
                    coeff_mat.sub_row(row, m_row);
                    coeff_mat.write([row, var_index], T::zero());
                }
            }
        }
        for var_index in (1..coeff_mat.width - 1).rev() {
            let num_a = coeff_mat[[var_index, var_index]];
            let i = [var_index, coeff_mat.width - 1];
            coeff_mat[i] /= num_a;
            coeff_mat.write([var_index, var_index], T::one());
            for row in 0..var_index {
                let num_b = coeff_mat[[row, var_index]];
                if num_b.is_infinite() {
                    return None;
                }
                if !num_b.is_zero() {
                    let m_val = coeff_mat[[var_index, coeff_mat.width - 1]] * num_b;
                    let i = [var_index, coeff_mat.width - 1];
                    coeff_mat[i] -= m_val;
                    coeff_mat.write([row, var_index], T::zero());
                }
            }
        }

        Some(coeff_mat)
    }

    pub fn simul_result<T>(mat: Matrix<T>, var_map: HashMap<String, usize>) -> Option<String>
    where
        T: num_traits::Num + Copy + fmt::Display,
    {
        let mut res = vec![None; mat.width - 1];
        for row in mat.iter_rows() {
            let mut one_flag = false;
            let mut pos = 0;
            for (i, e) in row[..row.len() - 1].iter().enumerate() {
                if e.is_one() && !one_flag {
                    one_flag = true;
                    pos = i;
                } else if !e.is_zero() {
                    return None;
                }
            }
            res[pos] = Some(row.last()?);
        }
        let mut out_str = String::from("\nSimultaneous solutions:\n");
        for (var, pos) in var_map {
            writeln!(out_str, "   {var} = {},", (*res.get(pos)?)?).ok()?;
        }

        Some(out_str)
    }

    fn find_non_zero_col<T>(mat: &Matrix<T>, col_i: usize) -> Option<usize>
    where
        T: num_traits::Zero,
    {
        mat.get_column_i(col_i)
            .skip(col_i)
            .position(|e| !e.is_zero())
            .and_then(|n| Some(n + col_i))
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn conv_test() {
            let s = "A -B +3C = 18\n9C -5A +D -234 S = 10".to_string();
            let a = string_to_aug_coeff_mat::<f32>(s, false).unwrap().0;
            assert_eq!(a.get_row(0), &[1.0, -1.0, 3.0, 0.0, 0.0, 18.0]);
            assert_eq!(a.get_row(1), &[-5.0, 0.0, 9.0, 1.0, -234.0, 10.0]);
        }

        #[test]
        fn solve_test() {
            let s = "A + B + C = 24\n2A - B = 0\n3A + 3B - C = 0".to_string();
            let (a, key_match) = string_to_aug_coeff_mat::<f32>(s, false).unwrap();
            let a = solve_eqs(a).unwrap();

            println!("{}", simul_result(a, key_match).unwrap());
        }
    }
}
