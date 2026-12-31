/// Declares the tensor types once: GGUF id, elements per block, bytes per block.
macro_rules! dtypes {
    ($($name:ident = $id:literal, $block:literal, $bytes:literal;)*) => {
        /// How a tensor's elements are stored.
        #[allow(non_camel_case_types)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub enum DType { $($name),* }

        impl DType {
            pub const ALL: &[DType] = &[$(DType::$name),*];

            pub fn from_id(id: u32) -> Option<Self> {
                match id { $($id => Some(Self::$name),)* _ => None }
            }
            pub const fn id(self) -> u32 {
                match self { $(Self::$name => $id),* }
            }
            /// Elements in one block; a row always holds whole blocks.
            pub const fn block_len(self) -> u64 {
                match self { $(Self::$name => $block),* }
            }
            pub const fn block_bytes(self) -> u64 {
                match self { $(Self::$name => $bytes),* }
            }
            pub const fn name(self) -> &'static str {
                match self { $(Self::$name => stringify!($name)),* }
            }
        }
    };
}

dtypes! {
    F32 = 0, 1, 4;
    F16 = 1, 1, 2;
    Q4_0 = 2, 32, 18;
    Q4_1 = 3, 32, 20;
    Q5_0 = 6, 32, 22;
    Q5_1 = 7, 32, 24;
    Q8_0 = 8, 32, 34;
    Q2_K = 10, 256, 84;
    Q3_K = 11, 256, 110;
    Q4_K = 12, 256, 144;
    Q5_K = 13, 256, 176;
    Q6_K = 14, 256, 210;
    IQ2_XXS = 16, 256, 66;
    IQ2_XS = 17, 256, 74;
    IQ3_XXS = 18, 256, 98;
    IQ1_S = 19, 256, 50;
    IQ4_NL = 20, 32, 18;
    IQ3_S = 21, 256, 110;
    IQ2_S = 22, 256, 82;
    IQ4_XS = 23, 256, 136;
    I8 = 24, 1, 1;
    I16 = 25, 1, 2;
    I32 = 26, 1, 4;
    I64 = 27, 1, 8;
    F64 = 28, 1, 8;
    IQ1_M = 29, 256, 56;
    BF16 = 30, 1, 2;
    Q2_0 = 42, 64, 18;
}

impl std::fmt::Display for DType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.pad(self.name())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_round_trip() {
        for &t in DType::ALL {
            assert_eq!(DType::from_id(t.id()), Some(t));
        }
        assert_eq!(DType::from_id(4), None);
    }
}
