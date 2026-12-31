use crate::sentence_split::split_sentences;
use crate::translate::{TokenAlignment, TranslationWithAlignment};

/// One translated sentence; alignment offsets are chars within the sentence.
pub(crate) struct AlignedSentence {
    pub(crate) target: String,
    pub(crate) alignments: Vec<TokenAlignment>,
}

/// Bookkeeping for sentence-level pre-splitting. For each Rust-level input
/// we record where its sentences land in a flat batch passed to the engine; the
/// recombine step uses that to stitch translations and alignment offsets
/// back into one per-input result.
pub(crate) struct SplitPlan {
    /// Flat list of sentences sent to the engine, in order.
    pub(crate) sentences: Vec<String>,
    /// For each Rust-level input: the range of indices into `sentences`
    /// occupied by that input's pieces, plus the source-side char offset
    /// of each sentence within the original input. The char offset lets
    /// us shift per-sentence alignment src ranges back into the original
    /// input's coordinate space.
    pub(crate) inputs: Vec<InputPieces>,
}

pub(crate) struct InputPieces {
    /// Half-open range into `SplitPlan::sentences` belonging to this input.
    pub(crate) range: std::ops::Range<usize>,
    /// `src_char_offsets[k]` is the char index (within the original input)
    /// at which sentence `range.start + k` begins. Used to re-base
    /// per-sentence src alignments.
    pub(crate) src_char_offsets: Vec<u64>,
}

impl SplitPlan {
    pub(crate) fn build(inputs: &[String]) -> Self {
        let mut sentences: Vec<String> = Vec::new();
        let mut input_meta = Vec::with_capacity(inputs.len());
        for input in inputs {
            let start = sentences.len();
            let mut src_char_offsets = Vec::new();
            for slice in split_sentences(input) {
                let byte_offset = slice.as_ptr() as usize - input.as_ptr() as usize;
                let char_offset = input[..byte_offset].chars().count() as u64;
                src_char_offsets.push(char_offset);
                sentences.push(slice.to_string());
            }
            let end = sentences.len();
            input_meta.push(InputPieces {
                range: start..end,
                src_char_offsets,
            });
        }
        SplitPlan {
            sentences,
            inputs: input_meta,
        }
    }

    pub(crate) fn recombine_strings(&self, translated: &[String]) -> Vec<String> {
        self.inputs
            .iter()
            .map(|input| {
                if input.range.is_empty() {
                    return String::new();
                }
                translated[input.range.clone()].join(" ")
            })
            .collect()
    }

    pub(crate) fn recombine_with_alignment(
        &self,
        inputs: &[String],
        raw: Vec<AlignedSentence>,
    ) -> Vec<TranslationWithAlignment> {
        self.inputs
            .iter()
            .zip(inputs.iter())
            .map(|(input, original)| {
                if input.range.is_empty() {
                    return TranslationWithAlignment {
                        source_text: original.clone(),
                        translated_text: String::new(),
                        alignments: Vec::new(),
                    };
                }
                let mut combined_target = String::new();
                let mut alignments = Vec::new();
                let mut tgt_char_cursor: u64 = 0;
                for (i, sentence_idx) in input.range.clone().enumerate() {
                    let res = &raw[sentence_idx];
                    let src_offset = input.src_char_offsets[i];
                    if i > 0 {
                        // Insert a single space between sentences in the
                        // combined target to match `recombine_strings`.
                        // The space char is "owned" by no alignment; the
                        // HTML pipeline's gap-fill uses neighbouring
                        // alignments to attribute it.
                        combined_target.push(' ');
                        tgt_char_cursor += 1;
                    }
                    combined_target.push_str(&res.target);
                    for a in &res.alignments {
                        alignments.push(TokenAlignment {
                            src_begin: src_offset + a.src_begin,
                            src_end: src_offset + a.src_end,
                            tgt_begin: tgt_char_cursor + a.tgt_begin,
                            tgt_end: tgt_char_cursor + a.tgt_end,
                        });
                    }
                    tgt_char_cursor += res.target.chars().count() as u64;
                }
                TranslationWithAlignment {
                    source_text: original.clone(),
                    translated_text: combined_target,
                    alignments,
                }
            })
            .collect()
    }
}
