use std::collections::{HashMap, HashSet};

use serde::Deserialize;

use crate::api::LanguageCode;
use crate::language::Language;
use crate::tts::TtsEngine;

use super::model::{
    AsrEngine, AsrModelLanguage, AsrPack, AssetFileV2, AssetPackMetadataV2, CatalogSourcesV2,
    DictionaryEngine, DictionaryPack, FileRequirement, FileRole, InstallMarker, LanguageAsr,
    LanguageCatalog, LanguageFeature, LanguageInfo, LanguageResources, LanguageTtsRegionV2,
    LanguageTtsV2, MigrationEntry, OcrFileKind, OcrPack, PackKind, PackRecord, PpocrScript,
    SupportPack, TinyTranslateComponent, TranslationEngineKind, TranslationPack, TtsPack,
    ZipArchive, tts_pack_ids_from_config,
};

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
struct CatalogSourcesWire {
    language_index_version: i32,
    language_index_updated_at: i64,
    dictionary_index_version: i32,
    dictionary_index_updated_at: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
struct LanguageMetaWire {
    code: String,
    name: String,
    #[serde(rename = "shortName")]
    short_name: String,
    script: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct LanguageAssetsWire {
    #[serde(default)]
    translate: Vec<String>,
    #[serde(default)]
    ocr: HashMap<String, String>,
    dictionary: Option<String>,
    #[serde(default)]
    support: Vec<String>,
    asr: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct LanguageTtsRegionWire {
    #[serde(default)]
    display_name: Option<String>,
    #[serde(default)]
    voices: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct LanguageTtsWire {
    default_region: Option<String>,
    #[serde(default)]
    regions: HashMap<String, LanguageTtsRegionWire>,
    #[serde(default)]
    sample_text: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
struct LanguageEntryWire {
    meta: LanguageMetaWire,
    #[serde(default)]
    assets: LanguageAssetsWire,
    #[serde(default)]
    tts: Option<LanguageTtsWire>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
struct AssetFileWire {
    name: String,
    size_bytes: u64,
    install_path: String,
    url: String,
    source_path: Option<String>,
    archive_format: Option<String>,
    extract_to: Option<String>,
    #[serde(default)]
    delete_after_extract: bool,
    install_marker_path: Option<String>,
    install_marker_version: Option<i32>,
    role: String,
    priority: i32,
    #[serde(default)]
    optional: bool,
    #[serde(default)]
    replaces: Vec<String>,
    #[serde(default)]
    kind: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct AssetPackMetadataWire {
    date: Option<i64>,
    #[serde(rename = "type")]
    type_name: Option<String>,
    word_count: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
struct PackCommonWire {
    files: Vec<AssetFileWire>,
    #[serde(default)]
    depends_on: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase", tag = "feature")]
enum AssetPackWire {
    #[serde(rename = "translation")]
    Translation {
        from: String,
        to: String,
        #[serde(default)]
        experimental: bool,
        engine: String,
        #[serde(flatten)]
        common: PackCommonWire,
    },
    #[serde(rename = "tinytranslateComponent")]
    TinyTranslateComponent {
        #[serde(default)]
        language: Option<String>,
        #[serde(flatten)]
        common: PackCommonWire,
    },
    #[serde(rename = "ocr")]
    Ocr {
        engine: String,
        #[serde(default)]
        role: Option<String>,
        #[serde(default)]
        script: Option<String>,
        #[serde(default)]
        language: Option<String>,
        #[serde(flatten)]
        common: PackCommonWire,
    },
    #[serde(rename = "tts")]
    Tts {
        language: String,
        engine: Option<String>,
        #[serde(rename = "auxRole")]
        aux_role: String,
        locale: Option<String>,
        region: Option<String>,
        voice: Option<String>,
        quality: Option<String>,
        #[serde(default)]
        speakers: Vec<String>,
        #[serde(rename = "defaultSpeakerId")]
        default_speaker_id: Option<i32>,
        #[serde(rename = "sampleUrl", default)]
        sample_url: Option<String>,
        #[serde(flatten)]
        common: PackCommonWire,
    },
    #[serde(rename = "dictionary")]
    Dictionary {
        engine: String,
        language: Option<String>,
        #[serde(rename = "dictionaryCode")]
        dictionary_code: String,
        metadata: Option<AssetPackMetadataWire>,
        #[serde(flatten)]
        common: PackCommonWire,
    },
    #[serde(rename = "support")]
    Support {
        language: Option<String>,
        #[serde(default)]
        languages: Vec<String>,
        #[serde(default)]
        aliases: Vec<String>,
        kind: Option<String>,
        metadata: Option<AssetPackMetadataWire>,
        #[serde(flatten)]
        common: PackCommonWire,
    },
    #[serde(rename = "asr")]
    Asr {
        engine: String,
        languages: HashMap<String, String>,
        #[serde(flatten)]
        common: PackCommonWire,
    },
    #[serde(other)]
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
struct MigrationEntryWire {
    onnx: String,
    mnn: String,
    quant_bits: i32,
    onnx_bytes: u64,
    mnn_bytes: u64,
    feature: String,
}

impl From<MigrationEntryWire> for MigrationEntry {
    fn from(value: MigrationEntryWire) -> Self {
        Self {
            onnx: value.onnx,
            mnn: value.mnn,
            quant_bits: value.quant_bits,
            onnx_bytes: value.onnx_bytes,
            mnn_bytes: value.mnn_bytes,
            feature: value.feature,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
struct LanguageCatalogWire {
    format_version: i32,
    generated_at: i64,
    dictionary_version: i32,
    sources: CatalogSourcesWire,
    languages: HashMap<String, LanguageEntryWire>,
    packs: HashMap<String, AssetPackWire>,
    #[serde(default)]
    migrations: Vec<MigrationEntryWire>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct CatalogHeaderWire {
    format_version: i32,
    generated_at: i64,
}

impl From<CatalogSourcesWire> for CatalogSourcesV2 {
    fn from(value: CatalogSourcesWire) -> Self {
        Self {
            language_index_version: value.language_index_version,
            language_index_updated_at: value.language_index_updated_at,
            dictionary_index_version: value.dictionary_index_version,
            dictionary_index_updated_at: value.dictionary_index_updated_at,
        }
    }
}

impl TryFrom<AssetFileWire> for AssetFileV2 {
    type Error = String;

    fn try_from(value: AssetFileWire) -> Result<Self, Self::Error> {
        let marker = match (
            normalized(value.install_marker_path),
            value.install_marker_version,
        ) {
            (None, None) => None,
            (Some(path), Some(version)) => Some(InstallMarker { path, version }),
            _ => {
                return Err(format!(
                    "install marker for {} needs both a path and a version",
                    value.install_path
                ));
            }
        };
        // The marker is the only thing that says an extracted archive is installed (the archive
        // itself is usually deleted), and a marker means nothing without one.
        let archive = match (normalized(value.archive_format).as_deref(), marker) {
            (None, None) => None,
            (None, Some(_)) => {
                return Err(format!(
                    "{} has an install marker but is not an archive",
                    value.install_path
                ));
            }
            (Some("zip"), Some(marker)) => {
                let extract_to = normalized(value.extract_to)
                    .ok_or_else(|| format!("zip file {} has no extractTo", value.install_path))?;
                let (extract_to, root_dir) = archive_layout(&extract_to, &marker.path)?;
                Some(ZipArchive {
                    extract_to,
                    root_dir,
                    delete_after_extract: value.delete_after_extract,
                    marker,
                })
            }
            (Some("zip"), None) => {
                return Err(format!(
                    "zip file {} has no install marker",
                    value.install_path
                ));
            }
            (Some(other), _) => {
                return Err(format!(
                    "unsupported archiveFormat {other} for {}",
                    value.install_path
                ));
            }
        };
        Ok(Self {
            name: value.name,
            size_bytes: value.size_bytes,
            install_path: value.install_path,
            url: value.url,
            source_path: normalized(value.source_path),
            archive,
            role: FileRole::new(value.role),
            priority: value.priority,
            requirement: if value.optional {
                FileRequirement::Optional
            } else {
                FileRequirement::Required
            },
            replaces: value.replaces,
            ocr_kind: None,
        })
    }
}

// Splits a marker path into the archive's extraction directory and its single
// top-level directory, which must sit directly under that extraction directory.
fn archive_layout(extract_to: &str, marker_path: &str) -> Result<(String, String), String> {
    let extract_parts = relative_parts(extract_to)?;
    let marker_parts = relative_parts(marker_path)?;
    match marker_parts
        .split_last()
        .and_then(|(_, dir)| dir.split_last())
    {
        Some((root_dir, parent)) if parent == extract_parts.as_slice() => {
            Ok((extract_parts.join("/"), root_dir.to_string()))
        }
        _ => Err(format!(
            "install marker {marker_path} must sit in a directory directly under {extract_to}"
        )),
    }
}

fn relative_parts(path: &str) -> Result<Vec<&str>, String> {
    std::path::Path::new(path)
        .components()
        .filter_map(|component| match component {
            std::path::Component::CurDir => None,
            std::path::Component::Normal(part) => Some(
                part.to_str()
                    .ok_or_else(|| format!("{path} is not valid UTF-8")),
            ),
            _ => Some(Err(format!("{path} must stay inside the install root"))),
        })
        .collect()
}

// A file this build can't install (an archive format added by a newer catalog)
// makes its whole pack uninstallable, so the pack is dropped like an unknown one.
fn parse_files(files: Vec<AssetFileWire>) -> Option<Vec<AssetFileV2>> {
    files
        .into_iter()
        .map(AssetFileV2::try_from)
        .collect::<Result<Vec<_>, _>>()
        .inspect_err(|error| log::warn!("dropping pack: {error}"))
        .ok()
}

/// Like `parse_files`, but a file of a kind this build can't run is left out, so that a newer
/// model in the catalog doesn't replace the one this build can. The pack is dropped only when
/// that leaves nothing for a role it needs.
fn parse_ocr_files(files: Vec<AssetFileWire>) -> Option<Vec<AssetFileV2>> {
    let mut known: Vec<AssetFileV2> = Vec::new();
    let mut needed: HashSet<FileRole> = HashSet::new();
    for wire in files {
        let Some(kind) = wire.kind.clone() else {
            log::warn!("dropping pack: ocr file {} has no kind", wire.install_path);
            return None;
        };
        let file = parse_files(vec![wire])?.remove(0);
        if file.requirement == FileRequirement::Required && !matches!(file.role, FileRole::Other(_))
        {
            needed.insert(file.role.clone());
        }
        let Some(ocr_kind) = OcrFileKind::from_wire(&file.role, &kind) else {
            log::warn!("skipping {}: unknown kind {kind}", file.install_path);
            continue;
        };
        known.push(AssetFileV2 {
            ocr_kind: Some(ocr_kind),
            ..file
        });
    }
    let missing = needed
        .iter()
        .find(|role| !known.iter().any(|file| &file.role == *role));
    if let Some(role) = missing {
        log::warn!("dropping pack: no {} of a known kind", role.as_str());
        return None;
    }
    Some(known)
}

impl From<AssetPackMetadataWire> for AssetPackMetadataV2 {
    fn from(value: AssetPackMetadataWire) -> Self {
        Self {
            date: value.date,
            type_name: value.type_name.filter(|value| !value.is_empty()),
            word_count: value.word_count,
        }
    }
}

fn normalized(value: Option<String>) -> Option<String> {
    value.filter(|value| !value.is_empty())
}

fn parse_ocr_pack(engine: &str, role: Option<&str>, script: Option<&str>) -> Option<OcrPack> {
    match engine {
        "ppocr" => match role? {
            "detector" => Some(OcrPack::PpocrDetector),
            "recognizer" => {
                let script = PpocrScript::from_slug(script?)?;
                Some(OcrPack::PpocrRecognizer { script })
            }
            _ => None,
        },
        _ => None,
    }
}

impl AssetPackWire {
    fn into_record(self, id: String) -> Option<PackRecord> {
        Some(match self {
            AssetPackWire::Translation {
                from,
                to,
                experimental,
                engine,
                common,
            } => PackRecord {
                id,
                files: parse_files(common.files)?,
                depends_on: common.depends_on,
                kind: PackKind::Translation(TranslationPack {
                    from,
                    to,
                    experimental,
                    engine: TranslationEngineKind::from_wire(&engine)?,
                }),
            },
            AssetPackWire::TinyTranslateComponent { language, common } => PackRecord {
                id,
                files: parse_files(common.files)?,
                depends_on: common.depends_on,
                kind: PackKind::TinyTranslateComponent(match normalized(language) {
                    Some(code) => TinyTranslateComponent::Language(LanguageCode::from(code)),
                    None => TinyTranslateComponent::Core,
                }),
            },
            AssetPackWire::Ocr {
                engine,
                role,
                script,
                language: _,
                common,
            } => {
                let ocr_pack = parse_ocr_pack(&engine, role.as_deref(), script.as_deref())?;
                PackRecord {
                    id,
                    files: parse_ocr_files(common.files)?,
                    depends_on: common.depends_on,
                    kind: PackKind::Ocr(ocr_pack),
                }
            }
            AssetPackWire::Tts {
                language,
                engine,
                aux_role,
                locale,
                region,
                voice,
                quality,
                speakers,
                default_speaker_id,
                sample_url,
                common,
            } => PackRecord {
                id,
                files: parse_files(common.files)?,
                depends_on: common.depends_on,
                kind: PackKind::Tts(TtsPack {
                    language,
                    engine: TtsEngine::from_wire(engine.as_deref()?)?,
                    aux_role: FileRole::new(aux_role),
                    locale: normalized(locale),
                    region: normalized(region),
                    voice: normalized(voice),
                    quality: normalized(quality),
                    speakers,
                    default_speaker_id,
                    sample_url: normalized(sample_url),
                }),
            },
            AssetPackWire::Dictionary {
                engine,
                language,
                dictionary_code,
                metadata,
                common,
            } => PackRecord {
                id,
                files: parse_files(common.files)?,
                depends_on: common.depends_on,
                kind: PackKind::Dictionary(DictionaryPack {
                    engine: DictionaryEngine::from_wire(&engine)?,
                    language: normalized(language),
                    dictionary_code,
                    metadata: metadata.map(Into::into),
                }),
            },
            AssetPackWire::Support {
                language,
                languages,
                aliases,
                kind,
                metadata,
                common,
            } => PackRecord {
                id,
                files: parse_files(common.files)?,
                depends_on: common.depends_on,
                kind: PackKind::Support(SupportPack {
                    language: normalized(language),
                    languages,
                    aliases,
                    kind: normalized(kind),
                    metadata: metadata.map(Into::into),
                }),
            },
            AssetPackWire::Asr {
                engine,
                languages,
                common,
            } => PackRecord {
                id,
                files: parse_files(common.files)?,
                depends_on: common.depends_on,
                kind: PackKind::Asr(AsrPack {
                    engine: AsrEngine::from_wire(&engine)?,
                    languages: languages
                        .into_iter()
                        .map(|(code, model_code)| {
                            (LanguageCode::from(code), AsrModelLanguage::new(model_code))
                        })
                        .collect(),
                }),
            },
            AssetPackWire::Unknown => return None,
        })
    }
}

fn compile_tts_config(value: Option<LanguageTtsWire>) -> Option<LanguageTtsV2> {
    let value = value?;
    let mut regions = value
        .regions
        .into_iter()
        .map(|(region_code, region)| {
            let display_name = region
                .display_name
                .filter(|value| !value.is_empty())
                .unwrap_or_else(|| region_code.clone());
            (
                region_code,
                LanguageTtsRegionV2 {
                    display_name,
                    voices: region.voices,
                },
            )
        })
        .collect::<Vec<_>>();
    regions.sort_by(|left, right| left.0.cmp(&right.0));
    Some(LanguageTtsV2 {
        default_region: value.default_region.filter(|value| !value.is_empty()),
        regions,
        sample_text: value.sample_text.filter(|value| !value.is_empty()),
    })
}

fn resolve_language_asr(
    language_code: &str,
    pack_id: String,
    packs: &HashMap<String, PackRecord>,
    unsupported_asr_pack_ids: &HashSet<String>,
) -> Result<Option<LanguageAsr>, String> {
    // A newer catalog can move a language to a speech engine this build
    // predates; that must not sink the whole catalog.
    if unsupported_asr_pack_ids.contains(&pack_id) {
        log::warn!("language {language_code} needs unsupported asr pack {pack_id}");
        return Ok(None);
    }
    let pack = packs
        .get(&pack_id)
        .ok_or_else(|| format!("language {language_code} references missing asr pack {pack_id}"))?;
    let PackKind::Asr(asr) = &pack.kind else {
        return Err(format!(
            "language {language_code} references {pack_id} for asr, which is not an asr pack"
        ));
    };
    let model_language = asr
        .languages
        .get(&LanguageCode::from(language_code))
        .cloned()
        .ok_or_else(|| {
            format!("asr pack {pack_id} does not map language {language_code} that references it")
        })?;
    Ok(Some(LanguageAsr {
        pack_id,
        model_language,
    }))
}

fn compile_language_info(
    entry: LanguageEntryWire,
    packs: &HashMap<String, PackRecord>,
    unsupported_asr_pack_ids: &HashSet<String>,
) -> Result<LanguageInfo, String> {
    let asr = entry
        .assets
        .asr
        .map(|pack_id| {
            resolve_language_asr(&entry.meta.code, pack_id, packs, unsupported_asr_pack_ids)
        })
        .transpose()?
        .flatten();
    let mut ocr_packs = entry.assets.ocr.into_iter().collect::<Vec<_>>();
    ocr_packs.sort_by(|left, right| left.0.cmp(&right.0));

    let resources = LanguageResources {
        translation_root_packs: entry.assets.translate,
        ocr_packs,
        dictionary_pack_id: entry.assets.dictionary.filter(|value| !value.is_empty()),
        support_root_packs: entry.assets.support,
        asr,
    };

    let dictionary_code = resources
        .dictionary_pack_id
        .as_ref()
        .and_then(|pack_id| packs.get(pack_id))
        .and_then(|pack| match &pack.kind {
            PackKind::Dictionary(dictionary) => Some(dictionary.dictionary_code.clone()),
            _ => None,
        })
        .unwrap_or_else(|| entry.meta.code.clone());
    let code = entry.meta.code.clone();

    // An unknown script must not sink the whole catalog: a newer catalog can
    // name a writing system this build predates, and every other language in it
    // still works.
    let writing_system = crate::script::WritingSystem::from_iso15924(&entry.meta.script)
        .unwrap_or_else(|| {
            log::warn!(
                "language {code} declares unknown script {:?}; treating as Other",
                entry.meta.script
            );
            crate::script::WritingSystem::Single(crate::script::Script::Other)
        });

    Ok(LanguageInfo {
        language: Language {
            code: code.clone(),
            display_name: entry.meta.name,
            short_display_name: entry.meta.short_name,
            script: writing_system.script(),
            writing_system,
            dictionary_code,
        },
        resources,
        tts: compile_tts_config(entry.tts),
    })
}

pub fn parse_language_catalog(json: &str) -> Result<LanguageCatalog, String> {
    let wire =
        serde_json::from_str::<LanguageCatalogWire>(json).map_err(|error| error.to_string())?;
    let asr_pack_ids = wire
        .packs
        .iter()
        .filter(|(_, pack)| matches!(pack, AssetPackWire::Asr { .. }))
        .map(|(id, _)| id.clone())
        .collect::<HashSet<_>>();
    let packs = wire
        .packs
        .into_iter()
        .filter_map(|(id, pack)| pack.into_record(id.clone()).map(|record| (id, record)))
        .collect::<HashMap<_, _>>();
    let unsupported_asr_pack_ids = asr_pack_ids
        .into_iter()
        .filter(|id| !packs.contains_key(id))
        .collect::<HashSet<_>>();

    let mut languages = HashMap::new();
    for (code, entry) in wire.languages {
        let info = compile_language_info(entry, &packs, &unsupported_asr_pack_ids)?;
        languages.insert(code, info);
    }

    let translation_pack_ids = packs
        .iter()
        .filter_map(|(id, pack)| match &pack.kind {
            PackKind::Translation(direction) => {
                Some(((direction.from.clone(), direction.to.clone()), id.clone()))
            }
            _ => None,
        })
        .collect::<HashMap<_, _>>();

    let dictionary_pack_ids_by_code = packs
        .iter()
        .filter_map(|(id, pack)| match &pack.kind {
            PackKind::Dictionary(dictionary) => {
                Some((dictionary.dictionary_code.clone(), id.clone()))
            }
            _ => None,
        })
        .collect::<HashMap<_, _>>();

    let mut root_pack_ids_by_language_feature = HashMap::new();
    for (language_code, info) in &languages {
        root_pack_ids_by_language_feature.insert(
            (language_code.clone(), LanguageFeature::Translation),
            info.resources.translation_root_packs.clone(),
        );
        root_pack_ids_by_language_feature.insert(
            (language_code.clone(), LanguageFeature::Ocr),
            info.resources
                .ocr_packs
                .iter()
                .map(|(_, pack_id)| pack_id.clone())
                .collect(),
        );
        root_pack_ids_by_language_feature.insert(
            (language_code.clone(), LanguageFeature::Support),
            info.resources.support_root_packs.clone(),
        );
        root_pack_ids_by_language_feature.insert(
            (language_code.clone(), LanguageFeature::Dictionary),
            info.resources.dictionary_pack_id.iter().cloned().collect(),
        );
        let tts_pack_ids = info
            .tts
            .as_ref()
            .map(tts_pack_ids_from_config)
            .unwrap_or_default();
        root_pack_ids_by_language_feature
            .insert((language_code.clone(), LanguageFeature::Tts), tts_pack_ids);
    }

    Ok(LanguageCatalog {
        format_version: wire.format_version,
        generated_at: wire.generated_at,
        dictionary_version: wire.dictionary_version,
        sources: wire.sources.into(),
        languages,
        packs,
        translation_pack_ids,
        dictionary_pack_ids_by_code,
        root_pack_ids_by_language_feature,
        migrations: wire
            .migrations
            .into_iter()
            .map(MigrationEntry::from)
            .collect(),
    })
}

/// The first version where every pack or file says which engine or kind it is.
const MIN_FORMAT_VERSION: i32 = 8;

pub fn parse_and_validate_catalog(json: &str) -> Result<LanguageCatalog, String> {
    let catalog = parse_language_catalog(json)?;
    if catalog.format_version < MIN_FORMAT_VERSION {
        return Err(format!(
            "Unsupported catalog formatVersion={}",
            catalog.format_version
        ));
    }
    Ok(catalog)
}

pub fn select_best_catalog<'a>(
    bundled_json: &'a str,
    disk_json: Option<&'a str>,
) -> Result<&'a str, String> {
    let parse_header = |json: &str| -> Result<CatalogHeaderWire, String> {
        let header =
            serde_json::from_str::<CatalogHeaderWire>(json).map_err(|error| error.to_string())?;
        if header.format_version < MIN_FORMAT_VERSION {
            return Err(format!(
                "Unsupported catalog formatVersion={}",
                header.format_version
            ));
        }
        Ok(header)
    };

    let bundled = parse_header(bundled_json);
    let disk = disk_json.map(parse_header).transpose();

    match (bundled, disk) {
        (Ok(bundled_header), Ok(Some(disk_header))) => {
            if disk_header.generated_at >= bundled_header.generated_at {
                Ok(disk_json.expect("disk_json present when disk catalog parsed"))
            } else {
                Ok(bundled_json)
            }
        }
        (Ok(_), Ok(None)) => Ok(bundled_json),
        (Err(_), Ok(Some(_))) => Ok(disk_json.expect("disk_json present when disk catalog parsed")),
        (Ok(_), Err(_)) => Ok(bundled_json),
        (Err(bundled_error), Ok(None)) => Err(bundled_error),
        (Err(bundled_error), Err(disk_error)) => Err(format!(
            "Bundled catalog invalid: {bundled_error}; disk catalog invalid: {disk_error}"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::parse_language_catalog;
    use crate::api::LanguageCode;
    use crate::script::Script;

    fn catalog_with_scripts(entries: &[(&str, &str)]) -> String {
        let languages = entries
            .iter()
            .map(|(code, script)| {
                format!(
                    r#""{code}":{{"meta":{{"code":"{code}","name":"{code}","shortName":"{code}","script":"{script}"}}}}"#
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        format!(
            r#"{{"formatVersion":6,"generatedAt":0,"dictionaryVersion":1,
               "sources":{{"languageIndexVersion":1,"languageIndexUpdatedAt":0,
                           "dictionaryIndexVersion":1,"dictionaryIndexUpdatedAt":0}},
               "languages":{{{languages}}},"packs":{{}}}}"#
        )
    }

    /// The catalog is the only source for a language's writing system. Uyghur
    /// regressed once because a second, hand-maintained table did not list it
    /// and defaulted to Latin, which romanized Arabic-script text into nothing
    /// the voice could pronounce.
    #[test]
    fn script_comes_from_the_catalog() {
        let json = catalog_with_scripts(&[("ug", "Arab"), ("en", "Latn"), ("ja", "Jpan")]);
        let catalog = parse_language_catalog(&json).expect("catalog parses");

        assert_eq!(
            catalog.script_for(&LanguageCode::from("ug")),
            Some(Script::Arabic)
        );
        assert_eq!(
            catalog.script_for(&LanguageCode::from("en")),
            Some(Script::Latin)
        );
        assert_eq!(
            catalog.script_for(&LanguageCode::from("ja")),
            Some(Script::Hiragana)
        );
        assert_eq!(catalog.script_for(&LanguageCode::from("xx")), None);
    }

    /// A newer catalog may name a writing system this build predates. That
    /// language degrades to Other; the rest of the catalog still loads.
    #[test]
    fn unknown_script_does_not_sink_the_catalog() {
        let json = catalog_with_scripts(&[("iu", "Cans"), ("en", "Latn")]);
        let catalog = parse_language_catalog(&json).expect("catalog parses");

        assert_eq!(
            catalog.script_for(&LanguageCode::from("iu")),
            Some(Script::Other)
        );
        assert_eq!(
            catalog.script_for(&LanguageCode::from("en")),
            Some(Script::Latin)
        );
    }

    /// The camelCase field names the generator writes must match what the wire
    /// deserializes. `rename_all` does not reach struct-variant fields, so each
    /// multi-word field needs its own rename; a mismatch fails the whole catalog.
    #[test]
    fn tts_pack_reads_camelcase_aux_role() {
        use crate::catalog::{FileRole, PackKind};
        let json = r#"{"formatVersion":6,"generatedAt":0,"dictionaryVersion":1,
            "sources":{"languageIndexVersion":1,"languageIndexUpdatedAt":0,
                       "dictionaryIndexVersion":1,"dictionaryIndexUpdatedAt":0},
            "languages":{},
            "packs":{"tts-x":{"feature":"tts","language":"en","engine":"piper","auxRole":"sidecar",
              "files":[{"name":"v.mnn","sizeBytes":1,"installPath":"p","url":"u","role":"model","priority":0},
                       {"name":"v.onnx.json","sizeBytes":1,"installPath":"q","url":"u","role":"sidecar","priority":0}],
              "dependsOn":[]}}}"#;
        let catalog = parse_language_catalog(json).expect("tts pack with auxRole parses");
        let PackKind::Tts(tts) = &catalog.pack("tts-x").expect("pack present").kind else {
            panic!("expected a tts pack");
        };
        assert_eq!(tts.aux_role, FileRole::new("sidecar"));
    }

    #[test]
    fn tts_pack_of_unknown_engine_is_dropped() {
        let json = r#"{"formatVersion":6,"generatedAt":0,"dictionaryVersion":1,
            "sources":{"languageIndexVersion":1,"languageIndexUpdatedAt":0,
                       "dictionaryIndexVersion":1,"dictionaryIndexUpdatedAt":0},
            "languages":{},
            "packs":{"tts-x":{"feature":"tts","language":"en","engine":"future_vits","auxRole":"sidecar",
              "files":[{"name":"v.mnn","sizeBytes":1,"installPath":"p","url":"u","role":"model","priority":0}],
              "dependsOn":[]}}}"#;
        let catalog = parse_language_catalog(json).expect("catalog parses");
        assert!(catalog.pack("tts-x").is_none());
    }
}
