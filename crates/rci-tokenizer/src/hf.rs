//! HuggingFace `tokenizer.json` BPE with a `Metaspace` pre-tokenizer.
//!
//! This is the P0-5A sidecar path: it implements the HF encoding *mechanism* so a
//! declared `tokenizer.json` can be loaded, verified and used under an explicit
//! profile. It deliberately does **not** claim real-corpus Mistral parity; that
//! needs the published vocabulary and GGUF and stays P0-5B.
//!
//! Why a separate engine rather than an existing one:
//!
//! - [`crate::qwen::Qwen2Bpe`] is GPT-2 **byte-level** BPE: it maps bytes to a
//!   reversible Unicode alphabet and splits on a word regex. Metaspace does
//!   neither.
//! - [`crate::spm::SentencePieceBpe`] merges by **score** (greedy, highest score
//!   first). HF BPE merges by **rank** (lowest rank first). Those orders differ,
//!   and a score-based implementation cannot reproduce a rank-based vocabulary.
//!
//! Scope of fidelity: BPE `model` with optional `unk_token`, an optional
//! `Sequence[Prepend, Replace]` metaspace normalizer, a `Metaspace` or `null`
//! pre-tokenizer, and a `Metaspace`/`Strip` decoder. Any other pre-tokenizer,
//! normalizer, or model type is a named error rather than a silent
//! approximation, because guessing here yields plausible token ids that are
//! wrong.
//!
//! Decoding is not a strict inverse of encoding. HF's Metaspace decoder removes
//! exactly one leading space after mapping `▁` to a space, so `"  hello  "`
//! encodes and then decodes to `" hello  "`. That is reference behaviour, not a
//! defect here, and tests assert it rather than asserting a round trip that the
//! reference itself does not have.
use crate::{DecodeOptions, EncodeOptions, SpecialTokens, TokenId, TokenizerError, Vocabulary};
use std::collections::HashMap;

/// Metaspace's visible-space character.
const METASPACE: char = '\u{2581}';

/// How `prepend_scheme` adds the `▁` marker: before the first piece, or before
/// every piece.
///
/// HF's `Metaspace` prepends `▁` as part of pre-tokenization. `always` does it
/// for every piece; `first` does it only for the first, and only when the text
/// does not already start with `▁`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HfPrependScheme {
    /// `prepend_scheme="always"` (HF's default).
    Always,
    /// `prepend_scheme="first"`.
    First,
    /// `prepend_scheme="never"`: no marker is added.
    Never,
}

/// The normalizer shapes this engine implements.
///
/// Applied before pre-tokenization. Only these are accepted: anything else
/// changes the text, and approximating it yields plausible but wrong ids.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HfNormalizer {
    /// `Sequence[Prepend("▁"), Replace(" ", "▁")]`, in that order, both
    /// unconditional - the Mistral pre-#158 pipeline.
    PrependThenReplaceMetaspace,
}

impl HfNormalizer {
    fn apply(self, text: &mut String) {
        match self {
            Self::PrependThenReplaceMetaspace => {
                // Prepend runs first and is unconditional: text already
                // starting with `▁` gains a second one.
                let replaced: String = text
                    .chars()
                    .map(|ch| if ch == ' ' { METASPACE } else { ch })
                    .collect();
                text.clear();
                text.push(METASPACE);
                text.push_str(&replaced);
            }
        }
    }
}

/// How a vocabulary entry participates in encoding and decoding.
///
/// Closed: mirrors HF's token classification, which is the complete set for a
/// `tokenizer.json` `model.vocab`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HfTokenKind {
    /// A normal piece that participates in merges.
    Normal,
    /// The unknown token.
    Unknown,
    /// A control token such as `<s>`; never produced by merges.
    Control,
    /// An added token supplied by `added_tokens`, matched literally.
    UserDefined,
}

/// One vocabulary entry.
#[derive(Debug, Clone)]
pub struct HfToken {
    pub piece: String,
    pub kind: HfTokenKind,
}

/// Resource bounds, mirroring the other tokenizer implementations.
#[derive(Debug, Clone, Copy)]
pub struct HfBpeLimits {
    pub max_vocabulary: usize,
    pub max_vocabulary_bytes: usize,
    pub max_merges: usize,
    pub max_piece_bytes: usize,
    pub max_input_bytes: usize,
}
impl Default for HfBpeLimits {
    fn default() -> Self {
        Self {
            max_vocabulary: 262144,
            max_vocabulary_bytes: 64 * 1024 * 1024,
            max_merges: 1 << 20,
            max_piece_bytes: 32768,
            max_input_bytes: 65536,
        }
    }
}

/// A rank-ordered merge rule: the pair is the map key, so only the rank and the
/// resulting id are stored.
#[derive(Debug, Clone, Copy)]
struct HfMerge {
    rank: u32,
    output: u32,
}

/// The normalization/pre-tokenization/decoding options a `tokenizer.json`
/// declares, as far as this engine implements them.
///
/// [`HfPipeline::default`] is the shape the original Metaspace-only fixtures
/// encoded: no normalizer, a splitting Metaspace pre-tokenizer that always
/// prepends, a leading-space-stripping decoder, and no byte fallback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HfPipeline {
    /// Normalizer applied before pre-tokenization.
    pub normalizer: Option<HfNormalizer>,
    /// Whether a `Metaspace` pre-tokenizer is present (`false` for `null`).
    pub metaspace: bool,
    /// How `▁` is prepended to pieces.
    pub prepend_scheme: HfPrependScheme,
    /// Whether Metaspace splits on every `▁`.
    pub split: bool,
    /// Whether the decoder removes one leading space.
    pub strip_leading_space: bool,
    /// Whether unknown bytes encode as `<0xXX>` tokens instead of `unk`.
    pub byte_fallback: bool,
}

impl Default for HfPipeline {
    fn default() -> Self {
        Self {
            normalizer: None,
            metaspace: true,
            prepend_scheme: HfPrependScheme::Always,
            split: true,
            strip_leading_space: true,
            byte_fallback: false,
        }
    }
}

/// HF BPE tokenizer with Metaspace pre-tokenization.
#[derive(Debug)]
pub struct HfBpeTokenizer {
    vocabulary: Vocabulary,
    tokens: Vec<HfToken>,
    /// Piece -> id, for literal pre-tokenizer output lookup.
    index: HashMap<String, u32>,
    /// `(left, right)` -> merge, for rank lookup during encoding.
    merges: HashMap<(u32, u32), HfMerge>,
    unknown: Option<u32>,
    limits: HfBpeLimits,
    retained: usize,
    pipeline: HfPipeline,
    /// Literal added tokens matched in input text before pre-tokenization,
    /// longest piece first.
    added: Vec<(String, u32)>,
}

fn invalid(reason: &'static str) -> TokenizerError {
    TokenizerError::InvalidVocabulary(reason)
}
fn limit(resource: &'static str, required: usize, bound: usize) -> Result<(), TokenizerError> {
    if required > bound {
        Err(TokenizerError::ResourceLimit {
            resource,
            required,
            limit: bound,
        })
    } else {
        Ok(())
    }
}

impl HfBpeTokenizer {
    /// Build from parsed `tokenizer.json` parts.
    ///
    /// `tokens` must be indexed by id: `tokens[id]` is the piece for that id.
    /// `merges` is `((left_id, right_id), output_id)` in rank order, so the first
    /// entry has rank 0.
    pub fn new(
        tokens: Vec<HfToken>,
        merges: Vec<((u32, u32), u32)>,
        specials: SpecialTokens,
        limits: HfBpeLimits,
    ) -> Result<Self, TokenizerError> {
        Self::with_pipeline(tokens, merges, specials, limits, HfPipeline::default())
    }

    /// Build with an explicit normalization/pre-tokenization pipeline.
    ///
    /// [`HfBpeTokenizer::new`] is this with no normalizer, `prepend_scheme`
    /// `always`, splitting on, and a leading-space-stripping decoder.
    /// `strip_leading_space` mirrors HF's `Strip(content=" ", start=1, stop=0)`
    /// decoder: exactly one leading space is removed, and only when the
    /// declaration says so.
    pub fn with_pipeline(
        tokens: Vec<HfToken>,
        merges: Vec<((u32, u32), u32)>,
        specials: SpecialTokens,
        limits: HfBpeLimits,
        pipeline: HfPipeline,
    ) -> Result<Self, TokenizerError> {
        limit("vocabulary entries", tokens.len(), limits.max_vocabulary)?;
        limit("merge entries", merges.len(), limits.max_merges)?;
        let size = u32::try_from(tokens.len()).map_err(|_| TokenizerError::ArithmeticOverflow)?;
        let vocabulary = Vocabulary::new(size, specials)?;

        let mut retained = tokens
            .capacity()
            .checked_mul(std::mem::size_of::<HfToken>())
            .ok_or(TokenizerError::ArithmeticOverflow)?;
        let mut index = HashMap::new();
        let mut unknown = None;
        for (id, token) in tokens.iter().enumerate() {
            if token.piece.is_empty() {
                return Err(invalid("empty BPE piece"));
            }
            limit("piece bytes", token.piece.len(), limits.max_piece_bytes)?;
            retained = retained
                .checked_add(token.piece.capacity())
                .ok_or(TokenizerError::ArithmeticOverflow)?;
            if token.kind == HfTokenKind::Unknown && unknown.replace(id as u32).is_some() {
                return Err(invalid("multiple unknown tokens"));
            }
            // A duplicate piece would make encoding ambiguous; HF vocabularies are
            // unique by construction, so a collision means a malformed file.
            if index.insert(token.piece.clone(), id as u32).is_some() {
                return Err(invalid("duplicate BPE piece"));
            }
            retained = retained
                .checked_add(token.piece.capacity())
                .ok_or(TokenizerError::ArithmeticOverflow)?;
        }
        limit("vocabulary bytes", retained, limits.max_vocabulary_bytes)?;

        let mut table = HashMap::new();
        table
            .try_reserve(merges.len())
            .map_err(|_| TokenizerError::AllocationFailed)?;
        for (rank, ((left, right), output)) in merges.into_iter().enumerate() {
            let rank = u32::try_from(rank).map_err(|_| TokenizerError::ArithmeticOverflow)?;
            if left as usize >= tokens.len() || right as usize >= tokens.len() {
                return Err(invalid("merge references an id outside the vocabulary"));
            }
            if output as usize >= tokens.len() {
                return Err(invalid("merge output is outside the vocabulary"));
            }
            if table
                .insert((left, right), HfMerge { rank, output })
                .is_some()
            {
                return Err(invalid("duplicate merge pair"));
            }
        }

        // Control tokens are matched literally in input text before
        // pre-tokenization, as HF's added vocabulary does. Longest first, so a
        // token that is a prefix of another never wins at the same position.
        let mut added: Vec<(String, u32)> = tokens
            .iter()
            .enumerate()
            .filter(|(_, token)| token.kind == HfTokenKind::Control)
            .map(|(id, token)| (token.piece.clone(), id as u32))
            .collect();
        added.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.0.cmp(&b.0)));

        Ok(Self {
            vocabulary,
            tokens,
            index,
            merges: table,
            unknown,
            limits,
            retained,
            pipeline,
            added,
        })
    }

    pub fn vocabulary_size(&self) -> u32 {
        self.tokens.len() as u32
    }
    pub fn merge_count(&self) -> usize {
        self.merges.len()
    }
    pub fn unknown_token(&self) -> Option<u32> {
        self.unknown
    }
    pub fn retained_payload_bytes(&self) -> usize {
        self.retained
    }
    pub fn token(&self, id: TokenId) -> Result<&HfToken, TokenizerError> {
        self.tokens
            .get(id.0 as usize)
            .ok_or(TokenizerError::InvalidToken { index: None, id })
    }

    /// Split text into pre-tokenized pieces: normalize, then Metaspace.
    ///
    /// The order matches HF. The normalizer rewrites the text first. `Metaspace`
    /// then replaces every space with `▁`, splits on `▁` (`split=true`) or keeps
    /// the text whole (`split=false`), and finally `prepend_scheme` ensures the
    /// first or every piece starts with `▁`. With no pre-tokenizer (`null`), the
    /// normalized text is one piece and no marker is added.
    fn pre_tokenize(&self, text: &str) -> Vec<String> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut normalized = text.to_string();
        if let Some(normalizer) = self.pipeline.normalizer {
            normalizer.apply(&mut normalized);
        }
        if !self.pipeline.metaspace {
            return vec![normalized];
        }
        let replaced: String = normalized
            .chars()
            .map(|ch| if ch == ' ' { METASPACE } else { ch })
            .collect();
        let mut pieces = if self.pipeline.split {
            let mut pieces = Vec::new();
            let mut start = 0usize;
            for (offset, ch) in replaced.char_indices() {
                if offset == 0 || ch != METASPACE {
                    continue;
                }
                pieces.push(replaced[start..offset].to_string());
                start = offset;
            }
            pieces.push(replaced[start..].to_string());
            pieces
        } else {
            vec![replaced]
        };
        // `prepend_scheme` runs on the split result: it only adds a marker when
        // the piece does not already start with one.
        let prepend = |piece: &mut String| {
            if !piece.starts_with(METASPACE) {
                piece.insert(0, METASPACE);
            }
        };
        match self.pipeline.prepend_scheme {
            HfPrependScheme::Always => pieces.iter_mut().for_each(&prepend),
            HfPrependScheme::First => {
                if let Some(first) = pieces.first_mut() {
                    prepend(first);
                }
            }
            HfPrependScheme::Never => {}
        }
        pieces
    }

    /// Apply rank-ordered merges to one piece, emitting token ids.
    /// Pre-tokenize and encode one segment of input text.
    fn encode_segment(&self, text: &str, output: &mut Vec<TokenId>) -> Result<(), TokenizerError> {
        for piece in self.pre_tokenize(text) {
            self.encode_piece(&piece, output)?;
        }
        Ok(())
    }

    fn encode_piece(&self, piece: &str, output: &mut Vec<TokenId>) -> Result<(), TokenizerError> {
        let mut symbols: Vec<u32> = Vec::new();
        symbols
            .try_reserve(piece.len())
            .map_err(|_| TokenizerError::AllocationFailed)?;
        // Initial symbols are characters, not bytes: HF BPE vocabularies are
        // character-symbol vocabularies.
        for ch in piece.chars() {
            let mut buf = [0u8; 4];
            let text = ch.encode_utf8(&mut buf);
            match self.index.get(text) {
                Some(id) => symbols.push(*id),
                None => {
                    // Byte fallback: an out-of-vocabulary character is emitted as
                    // one `<0xXX>` token per UTF-8 byte, which is how HF encodes
                    // control characters and unseen scripts. Only when every byte
                    // token exists; otherwise the unk policy applies.
                    let byte_ids = self.byte_fallback_ids(ch);
                    if let Some(ids) = byte_ids {
                        symbols.extend(ids);
                    } else {
                        match self.unknown {
                            // Deterministic unk substitution, named by policy rather
                            // than silently dropping the character.
                            Some(unk) => symbols.push(unk),
                            None => {
                                return Err(invalid(
                                    "character is outside the vocabulary and no unk token is declared",
                                ));
                            }
                        }
                    }
                }
            }
        }
        // Repeatedly merge the lowest-rank adjacent pair. Rank order is the
        // defining difference from score-based SPM.
        loop {
            let mut best: Option<(u32, usize)> = None;
            for i in 0..symbols.len().saturating_sub(1) {
                if let Some(merge) = self.merges.get(&(symbols[i], symbols[i + 1])) {
                    if best.is_none_or(|(rank, _)| merge.rank < rank) {
                        best = Some((merge.rank, i));
                    }
                }
            }
            let Some((_, at)) = best else { break };
            let pair = (symbols[at], symbols[at + 1]);
            let merge = self
                .merges
                .get(&pair)
                .expect("pair was just found in the merge table");
            symbols[at] = merge.output;
            symbols.remove(at + 1);
        }
        output.extend(symbols.into_iter().map(TokenId));
        Ok(())
    }

    /// `<0xXX>` ids for each UTF-8 byte of `ch`, or `None` unless byte fallback
    /// is enabled and every byte token exists in the vocabulary.
    fn byte_fallback_ids(&self, ch: char) -> Option<Vec<u32>> {
        if !self.pipeline.byte_fallback {
            return None;
        }
        let mut buf = [0u8; 4];
        let bytes = ch.encode_utf8(&mut buf).as_bytes();
        let mut ids = Vec::with_capacity(bytes.len());
        for byte in bytes {
            let piece = format!("<0x{byte:02X}>");
            ids.push(*self.index.get(&piece)?);
        }
        Some(ids)
    }

    /// Encode text. BOS/EOS insertion follows the caller's `EncodeOptions`.
    pub fn encode(
        &self,
        text: &str,
        options: EncodeOptions,
    ) -> Result<Vec<TokenId>, TokenizerError> {
        limit("input bytes", text.len(), self.limits.max_input_bytes)?;
        if options.add_bos && self.vocabulary.specials().bos.is_none() {
            return Err(TokenizerError::MissingSpecial("BOS"));
        }
        if options.add_eos && self.vocabulary.specials().eos.is_none() {
            return Err(TokenizerError::MissingSpecial("EOS"));
        }
        let mut output = Vec::new();
        if options.add_bos {
            output.push(self.vocabulary.specials().bos.expect("validated BOS"));
        }
        // Added tokens split the input first: they are emitted literally and
        // the text between them goes through the normal pipeline.
        let mut start = 0usize;
        let mut at = 0usize;
        while at < text.len() {
            if !text.is_char_boundary(at) {
                at += 1;
                continue;
            }
            match self
                .added
                .iter()
                .find(|(piece, _)| text[at..].starts_with(piece.as_str()))
            {
                Some((piece, id)) => {
                    self.encode_segment(&text[start..at], &mut output)?;
                    output.push(TokenId(*id));
                    at += piece.len();
                    start = at;
                }
                None => at += 1,
            }
        }
        self.encode_segment(&text[start..], &mut output)?;
        if options.add_eos {
            output.push(self.vocabulary.specials().eos.expect("validated EOS"));
        }
        self.vocabulary.validate(&output, options.max_tokens)?;
        Ok(output)
    }

    /// Decode ids to bytes, including incomplete UTF-8.
    ///
    /// `skip_special_tokens` drops control and unknown tokens. `▁` becomes a
    /// space, and exactly one leading space is removed, matching HF's Metaspace
    /// decoder.
    pub fn decode_bytes(
        &self,
        ids: &[TokenId],
        options: DecodeOptions,
    ) -> Result<Vec<u8>, TokenizerError> {
        self.vocabulary.validate(ids, options.max_tokens)?;
        let mut out: Vec<u8> = Vec::new();
        for id in ids {
            let token = &self.tokens[id.0 as usize];
            match token.kind {
                HfTokenKind::Control | HfTokenKind::Unknown if options.skip_special_tokens => {
                    continue;
                }
                HfTokenKind::Control | HfTokenKind::Unknown => {
                    out.extend_from_slice(token.piece.as_bytes());
                }
                HfTokenKind::Normal | HfTokenKind::UserDefined => {
                    // Byte-fallback tokens hold a raw byte, not their `<0xXX>`
                    // spelling; HF's ByteFallback decoder turns them back into
                    // bytes before UTF-8 reassembly.
                    if self.pipeline.byte_fallback {
                        if let Some(byte) = parse_byte_token(&token.piece) {
                            out.push(byte);
                            continue;
                        }
                    }
                    for ch in token.piece.chars() {
                        let mapped = if ch == METASPACE { ' ' } else { ch };
                        let mut buf = [0u8; 4];
                        out.extend_from_slice(mapped.encode_utf8(&mut buf).as_bytes());
                    }
                }
            }
            if out.len() > options.max_bytes {
                return Err(TokenizerError::ByteLimit {
                    required: out.len(),
                    limit: options.max_bytes,
                });
            }
        }
        // HF's Strip(content=" ", start=1, stop=0) runs on the whole decoded
        // string: exactly one leading space, if present. Doing this per token
        // would diverge when a control token precedes the first `▁`.
        if self.pipeline.strip_leading_space && out.starts_with(b" ") {
            out.remove(0);
        }
        Ok(out)
    }
}

/// The byte a `<0xXX>` token stands for, if the piece has exactly that shape.
fn parse_byte_token(piece: &str) -> Option<u8> {
    let hex = piece.strip_prefix("<0x")?.strip_suffix('>')?;
    if hex.len() != 2
        || !hex
            .chars()
            .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit())
    {
        return None;
    }
    u8::from_str_radix(hex, 16).ok()
}
