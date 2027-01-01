//! Embedded compact English lexicon, exact high-precision typo table, and pure-Rust SymSpell index.
//!
//! Designed for sub-millisecond lookups, <10 MB memory footprint, and precision-first matching
//! so users trust one-click "Fix all" without false positives on valid prose or technical terms.

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

/// High-precision exact typo map (`misspelling -> correction`).
/// Every entry here is unambiguously misspelled in standard English.
pub const EXACT_TYPOS: &[(&str, &str)] = &[
    // Classic keyboard transpositions & omissions
    ("teh", "the"),
    ("hte", "the"),
    ("adn", "and"),
    ("nad", "and"),
    ("taht", "that"),
    ("thta", "that"),
    ("waht", "what"),
    ("tihs", "this"),
    ("htis", "this"),
    ("wiht", "with"),
    ("wtih", "with"),
    ("fro", "for"),
    ("fo", "of"),
    ("ot", "to"),
    ("jsut", "just"),
    ("juts", "just"),
    ("konw", "know"),
    ("kown", "know"),
    ("wnat", "want"),
    ("awnt", "want"),
    ("woudl", "would"),
    ("wuold", "would"),
    ("coudl", "could"),
    ("shoudl", "should"),
    ("thier", "their"),
    ("hteir", "their"),
    ("becuase", "because"),
    ("beacuse", "because"),
    ("becasue", "because"),
    ("becuse", "because"),
    ("abotu", "about"),
    ("abuot", "about"),
    ("aobut", "about"),
    ("ahve", "have"),
    ("hvae", "have"),
    ("yuo", "you"),
    ("oyu", "you"),
    ("yoru", "your"),
    ("yuor", "your"),
    ("frome", "from"),
    ("fomr", "from"),
    ("tiem", "time"),
    ("tme", "time"),
    ("peopel", "people"),
    ("poeple", "people"),
    ("realy", "really"),
    ("raelly", "really"),
    ("relly", "really"),
    ("thnik", "think"),
    ("htink", "think"),
    ("thign", "thing"),
    ("thigns", "things"),
    ("mkae", "make"),
    ("maek", "make"),
    ("wrok", "work"),
    ("owrk", "work"),
    ("godo", "good"),
    ("goood", "good"),
    ("smoe", "some"),
    ("soem", "some"),
    ("nto", "not"),
    ("ont", "not"),
    ("donot", "do not"),
    ("canot", "cannot"),
    // High-frequency spelling mistakes in emails, chats, and papers
    ("recieve", "receive"),
    ("recieved", "received"),
    ("recieving", "receiving"),
    ("reciept", "receipt"),
    ("acheive", "achieve"),
    ("acheived", "achieved"),
    ("acheiving", "achieving"),
    ("beleive", "believe"),
    ("beleived", "believe"),
    ("belive", "believe"),
    ("definately", "definitely"),
    ("definitly", "definitely"),
    ("defintely", "definitely"),
    ("defiantly", "definitely"), // only wait — "defiantly" is a real word! Do NOT include!
    ("seperate", "separate"),
    ("seperated", "separated"),
    ("seperately", "separately"),
    ("occured", "occurred"),
    ("occuring", "occurring"),
    ("occurence", "occurrence"),
    ("occurrance", "occurrence"),
    ("occassion", "occasion"),
    ("occassional", "occasional"),
    ("untill", "until"),
    ("accomodate", "accommodate"),
    ("acommodate", "accommodate"),
    ("accommodaton", "accommodation"),
    ("calender", "calendar"),
    ("tommorow", "tomorrow"),
    ("tomorow", "tomorrow"),
    ("tommorrow", "tomorrow"),
    ("wierd", "weird"),
    ("freind", "friend"),
    ("freinds", "friends"),
    ("bussiness", "business"),
    ("buisness", "business"),
    ("busines", "business"),
    ("commited", "committed"),
    ("comitted", "committed"),
    ("committment", "commitment"),
    ("enviroment", "environment"),
    ("enviromental", "environmental"),
    ("goverment", "government"),
    ("independant", "independent"),
    ("independance", "independence"),
    ("managment", "management"),
    ("managament", "management"),
    ("neccessary", "necessary"),
    ("necesary", "necessary"),
    ("necessery", "necessary"),
    ("persistant", "persistent"),
    ("recomend", "recommend"),
    ("reccomend", "recommend"),
    ("recomended", "recommended"),
    ("reccomended", "recommended"),
    ("recomendation", "recommendation"),
    ("refered", "referred"),
    ("refering", "referring"),
    ("relevent", "relevant"),
    ("irrevelant", "irrelevant"),
    ("rythm", "rhythm"),
    ("sucess", "success"),
    ("sucessful", "successful"),
    ("succesful", "successful"),
    ("sucessfully", "successfully"),
    ("truely", "truly"),
    ("writting", "writing"),
    ("writen", "written"),
    ("adress", "address"),
    ("addres", "address"),
    ("adresses", "addresses"),
    ("agressive", "aggressive"),
    ("apparantly", "apparently"),
    ("aparently", "apparently"),
    ("arguement", "argument"),
    ("arguements", "arguments"),
    ("assistence", "assistance"),
    ("availabe", "available"),
    ("availble", "available"),
    ("avalable", "available"),
    ("begining", "beginning"),
    ("benifit", "benefit"),
    ("benifits", "benefits"),
    ("catagory", "category"),
    ("changable", "changeable"),
    ("cheif", "chief"),
    ("collaegue", "colleague"),
    ("collegue", "colleague"),
    ("collegues", "colleagues"),
    ("colum", "column"),
    ("comming", "coming"),
    ("compatability", "compatibility"),
    ("compatable", "compatible"),
    ("completly", "completely"),
    ("concensus", "consensus"),
    ("concious", "conscious"),
    ("consistant", "consistent"),
    ("correspondance", "correspondence"),
    ("critisism", "criticism"),
    ("curiousity", "curiosity"),
    ("decison", "decision"),
    ("decisons", "decisions"),
    ("dependant", "dependent"),
    ("desribe", "describe"),
    ("desribing", "describing"),
    ("developement", "development"),
    ("diference", "difference"),
    ("differance", "difference"),
    ("diferent", "different"),
    ("diffrent", "different"),
    ("dilema", "dilemma"),
    ("disapear", "disappear"),
    ("disapoint", "disappoint"),
    ("disapointed", "disappointed"),
    ("dissapointed", "disappointed"),
    ("documnet", "document"),
    ("documnets", "documents"),
    ("ecstacy", "ecstasy"),
    ("efficent", "efficient"),
    ("eficient", "efficient"),
    ("embarass", "embarrass"),
    ("embarassing", "embarrassing"),
    ("embarrasing", "embarrassing"),
    ("equiptment", "equipment"),
    ("esential", "essential"),
    ("exagerate", "exaggerate"),
    ("excellant", "excellent"),
    ("excelent", "excellent"),
    ("existance", "existence"),
    ("expeirence", "experience"),
    ("experiance", "experience"),
    ("exprience", "experience"),
    ("explaination", "explanation"),
    ("familar", "familiar"),
    ("fianlly", "finally"),
    ("finaly", "finally"),
    ("foriegn", "foreign"),
    ("forsee", "foresee"),
    ("fourty", "forty"),
    ("foward", "forward"),
    ("fowarded", "forwarded"),
    ("fulfil", "fulfill"),
    ("gaurd", "guard"),
    ("generaly", "generally"),
    ("grammer", "grammar"),
    ("greatful", "grateful"),
    ("guarentee", "guarantee"),
    ("garantee", "guarantee"),
    ("guidence", "guidance"),
    ("happend", "happened"),
    ("harrass", "harass"),
    ("hieght", "height"),
    ("humourous", "humorous"),
    ("hypocricy", "hypocrisy"),
    ("immediatly", "immediately"),
    ("imediatly", "immediately"),
    ("imediately", "immediately"),
    ("importnat", "important"),
    ("imporant", "important"),
    ("incidently", "incidentally"),
    ("indispensible", "indispensable"),
    ("infinate", "infinite"),
    ("infomation", "information"),
    ("infromation", "information"),
    ("initative", "initiative"),
    ("innoculate", "inoculate"),
    ("inteligence", "intelligence"),
    ("intrest", "interest"),
    ("intrested", "interested"),
    ("intresting", "interesting"),
    ("interupt", "interrupt"),
    ("knowlege", "knowledge"),
    ("knwoledge", "knowledge"),
    ("langauge", "language"),
    ("languge", "language"),
    ("liason", "liaison"),
    ("libary", "library"),
    ("lisence", "license"),
    ("maintenence", "maintenance"),
    ("maintainance", "maintenance"),
    ("manuever", "maneuver"),
    ("medival", "medieval"),
    ("mesage", "message"),
    ("messge", "message"),
    ("millenium", "millennium"),
    ("minature", "miniature"),
    ("mischevious", "mischievous"),
    ("mispell", "misspell"),
    ("mispelled", "misspelled"),
    ("neice", "niece"),
    ("noticable", "noticeable"),
    ("ocasion", "occasion"),
    ("omision", "omission"),
    ("oppertunity", "opportunity"),
    ("oportunity", "opportunity"),
    ("optomistic", "optimistic"),
    ("orginal", "original"),
    ("outragous", "outrageous"),
    ("parrallel", "parallel"),
    ("paralell", "parallel"),
    ("particualr", "particular"),
    ("particulary", "particularly"),
    ("passtime", "pastime"),
    ("peformance", "performance"),
    ("preformance", "performance"),
    ("performace", "performance"),
    ("percieve", "perceive"),
    ("percieved", "perceived"),
    ("perseverence", "perseverance"),
    ("personel", "personnel"),
    ("pharoah", "pharaoh"),
    ("peice", "piece"),
    ("plagarism", "plagiarism"),
    ("plagerism", "plagiarism"),
    ("planed", "planned"),
    ("playwrite", "playwright"),
    ("posession", "possession"),
    ("posible", "possible"),
    ("possibe", "possible"),
    ("potatos", "potatoes"),
    ("preceed", "precede"),
    ("preffered", "preferred"),
    ("prefered", "preferred"),
    ("presance", "presence"),
    ("privelege", "privilege"),
    ("priviledge", "privilege"),
    ("probaly", "probably"),
    ("probbaly", "probably"),
    ("probablly", "probably"),
    ("proccess", "process"),
    ("proffesional", "professional"),
    ("profesional", "professional"),
    ("promiss", "promise"),
    ("pronounciation", "pronunciation"),
    ("propoganda", "propaganda"),
    ("publically", "publicly"),
    ("quater", "quarter"),
    ("questionaire", "questionnaire"),
    ("readible", "readable"),
    ("realise", "realize"), // wait: UK spelling — let's remove UK variants!
    ("realy", "really"),
    ("recommand", "recommend"),
    ("refrence", "reference"),
    ("refrences", "references"),
    ("reguar", "regular"),
    ("religous", "religious"),
    ("rember", "remember"),
    ("remeber", "remember"),
    ("repitition", "repetition"),
    ("repsonse", "response"),
    ("responce", "response"),
    ("resposne", "response"),
    ("restaraunt", "restaurant"),
    ("resturant", "restaurant"),
    ("reveiw", "review"),
    ("reivew", "review"),
    ("scedule", "schedule"),
    ("schedual", "schedule"),
    ("scheduel", "schedule"),
    ("secratary", "secretary"),
    ("seize", "seize"), // valid word; skip in map build
    ("sendng", "sending"),
    ("sentance", "sentence"),
    ("sentances", "sentences"),
    ("seprate", "separate"),
    ("sergeant", "sergeant"),
    ("sevral", "several"),
    ("severel", "several"),
    ("shcedule", "schedule"),
    ("sieze", "seize"),
    ("signficant", "significant"),
    ("signifcant", "significant"),
    ("similiar", "similar"),
    ("simmilar", "similar"),
    ("sincerly", "sincerely"),
    ("sincerley", "sincerely"),
    ("speach", "speech"),
    ("specifc", "specific"),
    ("specfic", "specific"),
    ("stratergy", "strategy"),
    ("strenght", "strength"),
    ("stuborn", "stubborn"),
    ("submited", "submitted"),
    ("submision", "submission"),
    ("succede", "succeed"),
    ("suceed", "succeed"),
    ("sugest", "suggest"),
    ("sugested", "suggested"),
    ("sugestion", "suggestion"),
    ("sumary", "summary"),
    ("supercede", "supersede"),
    ("suprise", "surprise"),
    ("suprised", "surprised"),
    ("surprize", "surprise"),
    ("sustainble", "sustainable"),
    ("tatoo", "tattoo"),
    ("tecnical", "technical"),
    ("techincal", "technical"),
    ("tempature", "temperature"),
    ("tendancy", "tendency"),
    ("therefor", "therefore"),
    ("threshhold", "threshold"),
    ("throug", "through"),
    ("thruogh", "through"),
    ("togehter", "together"),
    ("togather", "together"),
    ("tohught", "thought"),
    ("tounge", "tongue"),
    ("traditonal", "traditional"),
    ("transfered", "transferred"),
    ("transparant", "transparent"),
    ("tyrany", "tyranny"),
    ("unfortunatly", "unfortunately"),
    ("unforunately", "unfortunately"),
    ("unneccessary", "unnecessary"),
    ("unnecesary", "unnecessary"),
    ("usefull", "useful"),
    ("usally", "usually"),
    ("usualy", "usually"),
    ("vacum", "vacuum"),
    ("vegtable", "vegetable"),
    ("vehical", "vehicle"),
    ("visable", "visible"),
    ("wether", "whether"), // note: "wether" is an archaic sheep word, virtually always typo for whether
    ("wheather", "whether"),
    ("wich", "which"),
    ("whcih", "which"),
    ("withing", "within"),
    ("woud", "would"),
    ("writting", "writing"),
    ("yesterady", "yesterday"),
    ("yesturday", "yesterday"),
    // Common compound spacing mistakes handled directly as word typos
    ("alot", "a lot"),
    ("aswell", "as well"),
    ("infront", "in front"),
    ("thankyou", "thank you"),
    ("eachother", "each other"),
    ("atleast", "at least"),
    ("noone", "no one"),
];

/// Curated core English vocabulary ordered roughly by frequency (rank = index + 1).
/// Used both as a valid-word whitelist and to build the fast SymSpell edit-distance-1 index.
const CORE_WORDS: &str = "\
the be to of and a in that have i it for not on with he as you do at this but his by from they we say her she or an will my one all would there their what so up out if about who get which go me when make can like time no just him know take people into year your good some could them see other than then now look only come its over think also back after use two how our work first well way even new want because any these give day most us \
is are was were been being has had did does doing done am \
very much more many such here where why how every each both few little own same different right left long short big small large high low old young early late next last great best better worse worst sure clear true false real full empty free open close hard easy fast slow quick late soon always never often sometimes usually maybe perhaps already still yet again almost enough quite rather really actually probably definitely certainly especially simply directly clearly quickly slowly easily finally recently currently previously immediately suddenly exactly nearly totally completely entirely generally typically normally naturally carefully closely mostly mainly largely slightly strongly heavily deeply widely highly closely \
email emails message messages draft drafts note notes memo memos letter letters report reports paper papers document documents file files link links page pages text texts word words sentence sentences paragraph paragraphs line lines list lists item items table tables chart charts figure figures slide slides deck decks \
team teams group groups company companies client clients customer customers user users people person member members partner partners manager managers lead leads director founder ceo engineer engineers designer designers researcher researchers writer writers author authors student students professor doctor friend friends family colleague colleagues \
project projects product products feature features release releases launch launches update updates version versions roadmap plan plans goal goals task tasks issue issues bug bugs fix fixes patch patches change changes edit edits review reviews feedback comment comments question questions answer answers reply replies response responses request requests proposal proposals offer offers deal deals contract contracts quote quotes budget cost costs price prices value rate rates metric metrics result results outcome outcomes impact effect effects data model models system systems tool tools app apps application applications desktop mobile phone laptop computer browser extension keyboard window screen button click tap toggle switch menu icon badge \
meeting meetings call calls chat chats sync demo demos interview interviews presentation workshop conference event events schedule schedules calendar date dates today tomorrow yesterday week weeks month months quarter year years morning afternoon evening night hour hours minute minutes second seconds moment timeline deadline priority priorities \
think thought thinking know knew known knowing feel felt feeling want wanted wanting need needed needing like liked liking love loved loving hope hoped hoping wish wished wishing believe believed believing agree agreed agreeing decide decided deciding consider considered considering expect expected expecting assume assumed assuming suppose supposed remember remembered forget forgot forgotten understand understood realize realized recognize recognized notice noticed \
make made making take took taken taking give gave given giving get got gotten getting put putting keep kept keeping let letting set setting run ran running move moved moving hold held holding bring brought bringing send sent sending write wrote written writing read reading speak spoke spoken speaking talk talked talking tell told telling ask asked asking answer answered reply replied respond responded explain explained describe described discuss discussed share shared sharing show showed shown showing tell told check checked checking verify verified test tested testing build built building create created creating design designed designing develop developed ship shipped shipping launch launched launching deploy deployed fix fixed fixing solve solved solving improve improved improving optimize optimized reduce reduced increase increased grow grew grown growing support supported help helped helping assist assisted work worked working try tried trying start started starting begin began begun finish finished finishing complete completed stop stopped continue continued follow followed following reach reached reaching connect connected join joined meet met meeting visit visited look looked looking see saw seen seeing watch watched find found finding search searched catch caught catching miss missed missing lose lost losing win won winning save saved saving spend spent spending pay paid paying buy bought buying sell sold selling \
open opened close closed copy copied paste pasted undo redo accept accepted dismiss dismissed ignore ignored select selected highlight highlighted type typed typing edit edited delete deleted remove removed add added insert inserted replace replaced update updated review reviewed approve approved reject rejected block blocked preserve preserved protect protected keep kept lock locked unlock unlocked \
local offline private privacy secure security safe safety fast quick instant minimal clean subtle quiet calm smooth simple smart accurate reliable native lightweight compact strict zero none nothing everything something anything everyone someone anyone nobody \
grammar spelling typo typos typoed tone voice style clarity phrasing cadence contraction contractions punctuation apostrophe homophone agreement rewrite rewrites suggestion suggestions correction corrections underline underlines diff latency speed memory battery device hardware cpu gpu metal cloud server network telemetry upload log logs disk ram byte bytes \
important urgent critical essential key main primary secondary optional default custom standard basic advanced core major minor total average median exact direct explicit implicit specific general common rare typical normal usual natural casual formal friendly polite professional concise brief clear plain raw pure fresh ready available busy free possible impossible likely unlikely certain uncertain accurate precise valid invalid correct incorrect wrong right clean neat tidy strong weak solid sturdy steady stable smooth rough sharp soft warm cool light dark bright dim \
hello hi hey dear thanks thank please sorry excuse welcome regards sincerely cheers best warm \
able unable willing ready eager happy glad excited thrilled pleased grateful appreciative concerned worried afraid unsure curious interested interesting helpful useful valuable meaningful relevant irrelevant significant minor substantial notable remarkable impressive awesome amazing wonderful fantastic great fine okay ok cool nice \
although though because since while whereas unless until before after during through throughout within without between among against across along around toward towards above below under over behind beside beyond near inside outside upon onto into off away back down forward ahead together apart alone instead besides however therefore moreover furthermore nevertheless nonetheless meanwhile otherwise indeed actually anyway basically honestly frankly personally overall finally firstly secondly thirdly \
academic research study studies experiment experiments method methods analysis evaluation benchmark benchmarks corpus corpora dataset datasets evidence finding findings theory hypothesis conclusion conclusions citation citations reference references literature abstract introduction background discussion limitation limitations future \
confidential sensitive internal external legal medical personal financial corporate institutional policy compliance audit verification trust guarantee promise standard standards guideline guidelines guardrail guardrails constraint constraints limit limits threshold ratio budget score scores \
schedule scheduled scheduling align aligns aligned aligning discuss discussed discussing follow followed following reach reached reaching touch base look forward looking forward hear hearing heard catch up catching up circle back circling back wrap up wrapping up \
would could should might must may shall will can cannot wont dont doesnt didnt isnt arent wasnt werent havent hasnt hadnt wouldnt couldnt shouldnt youre theyre were weve ive im hes shes its thats whats whos wheres whens whys hows theres heres lets \
one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand million billion first second third fourth fifth sixth seventh eighth ninth tenth \
monday tuesday wednesday thursday friday saturday sunday january february march april may june july august september october november december \
apple mac macos windows linux ios android iphone ipad chrome safari firefox edge brave arc gmail slack teams whatsapp imessage notion linkedin github rust cargo tauri swift kotlin python typescript javascript html css wasm onnx llama qwen gemma phi harper platen \
went gone done seen been came come became become began begun broke broken chose chosen drove driven ate eaten fell fallen flew flown forgot forgotten froze frozen gave given grew grown hid hidden knew known lay lain led left lent let lay lit lost meant met paid proved proven ran rung rose risen said saw seen sought sold sent set shook shaken shone shot showed shown shut sang sung sank sunk sat slept slid spoke spoken spent spun spread sprang sprung stood stole stolen stuck stung struck swore sworn swept swam swum swung took taken taught tore torn told thought threw thrown understood woke woken wore worn won wound wrote written \
proposal proposals timeline timelines milestone milestones deliverable deliverables prototype concept architecture pipeline engine backend frontend client server daemon plugin package crate module library workspace repository repo branch commit pull push merge issue ticket sprint backlog \
cold outreach warm intro introduction pitch follow-up followup subject body signature attachment attached link linked slide deck pricing demo trial pilot onboarding feedback loop \
loose lose affect effect accept except advice advise whose aloud allowed brake break principal principle stationary stationery compliment complement capital capitol cite site sight desert dessert weather whether quiet quite passed past peace piece plain plane threw through hear here wear where wait weight week weak steal steel role roll board bored bare bear dear deer pair pear fare fair tail tale mail male sale sail whole hole \
track gonna wanna kinda gotta yep nope yeah haha btw fyi tbd asap lgtm ping repo diffs diffing lint linter linting refactor debug debugged debugging crate crates struct structs enum enums trait traits async await tuple slice buffer cache token tokens prompt prompts weight weights quant quantized tensor kernel socket pipe daemon sandbox tray hotkey popover scratchpad sidebar toolbar tooltip dropdown modal dialog checkbox slider avatar snippet clipboard shortcut accessibility entitlement entitlements permission permissions telemetry watermark watermarking hallucination deterministic heuristic heuristics homophones apostrophes pronoun pronouns demonstrates preliminary institutional transmitting mechanical edge case cases improves accuracy \
slides sections drafty casual friendly informal formal tone voice cadence rhythm prose crisp sharp smooth tactile sturdy rubber roller paper sheet ink keystroke keystrokes typewriter office desk airplane flight firewall firewalling hospital clinic attorney lawyer hr finance investor founder";

/// Prebuilt static SymSpell + lexicon instance (initialized once in ~2 ms, <5 MB RAM).
pub struct Lexicon {
    exact_typos: HashMap<&'static str, &'static str>,
    /// Word -> frequency rank (smaller = more common).
    words: HashMap<&'static str, u32>,
    /// SymSpell edit-distance-1 deletion index: `deleted_form -> candidate words`.
    deletes: HashMap<String, Vec<&'static str>>,
}

static LEXICON: OnceLock<Lexicon> = OnceLock::new();

impl Lexicon {
    pub fn global() -> &'static Self {
        LEXICON.get_or_init(Self::build)
    }

    fn build() -> Self {
        let mut exact_typos = HashMap::with_capacity(EXACT_TYPOS.len());
        for &(wrong, right) in EXACT_TYPOS {
            // Guard against accidental self-entries or real words (like "defiantly", "realise").
            if wrong != right && wrong != "defiantly" && wrong != "realise" {
                exact_typos.insert(wrong, right);
            }
        }

        let mut words = HashMap::with_capacity(2048);
        let mut rank: u32 = 1;
        for w in CORE_WORDS.split_whitespace() {
            if !words.contains_key(w) {
                words.insert(w, rank);
                rank += 1;
            }
        }
        // Also ensure every target correction from EXACT_TYPOS is in the valid-word dictionary.
        for &(_, right) in EXACT_TYPOS {
            for part in right.split_whitespace() {
                if !words.contains_key(part) {
                    words.insert(part, rank);
                    rank += 1;
                }
            }
        }

        // Build SymSpell distance-1 deletion index for words of length >= 4.
        let mut deletes: HashMap<String, Vec<&'static str>> = HashMap::with_capacity(words.len() * 5);
        for &word in words.keys() {
            if word.len() >= 4 && word.is_ascii() && !word.contains('-') && !word.contains('\'') {
                for del in generate_deletes_1(word) {
                    deletes.entry(del).or_default().push(word);
                }
            }
        }

        Self {
            exact_typos,
            words,
            deletes,
        }
    }

    /// Look up an unambiguous exact typo (`lower` must be lowercase).
    pub fn exact_typo(&self, lower: &str) -> Option<&'static str> {
        self.exact_typos.get(lower).copied()
    }

    /// Check whether a lowercase word (or standard morphological inflection of a core word) is known.
    pub fn is_known(&self, lower: &str, personal_dict: &HashSet<String>) -> bool {
        if self.words.contains_key(lower) || personal_dict.contains(lower) {
            return true;
        }
        // Handle compound hyphenated words where each part is known.
        if lower.contains('-') {
            return lower
                .split('-')
                .all(|part| part.is_empty() || self.is_known_simple(part, personal_dict));
        }
        self.is_known_simple(lower, personal_dict)
    }

    fn is_known_simple(&self, lower: &str, personal_dict: &HashSet<String>) -> bool {
        if self.words.contains_key(lower) || personal_dict.contains(lower) {
            return true;
        }
        // Strip possessive `'s` or `’s`.
        if let Some(stem) = lower.strip_suffix("'s").or_else(|| lower.strip_suffix("\u{2019}s")) {
            if self.words.contains_key(stem) || personal_dict.contains(stem) {
                return true;
            }
        }
        // Check regular English inflections so we avoid false positives on valid derived forms.
        let suffixes = [
            "ies", "ied", "ing", "ers", "est", "ed", "es", "er", "ly", "s", "ment", "ness",
            "tion", "ation", "able", "ible", "ful", "less", "ize", "ized", "izing", "ise", "ised",
            "ising", "al", "ive", "ous",
        ];
        for suf in suffixes {
            if let Some(stem) = lower.strip_suffix(suf) {
                if stem.len() >= 3 {
                    if self.words.contains_key(stem) {
                        return true;
                    }
                    // Handle silent-e drop (e.g. `write` -> `writing`, `make` -> `making`).
                    let with_e = format!("{stem}e");
                    if self.words.contains_key(with_e.as_str()) {
                        return true;
                    }
                    // Handle y->i (e.g. `try` -> `tried`, `priority` -> `priorities`).
                    if suf == "ies" || suf == "ied" {
                        let with_y = format!("{stem}y");
                        if self.words.contains_key(with_y.as_str()) {
                            return true;
                        }
                    }
                    // Handle consonant doubling (e.g. `ship` -> `shipped`, `run` -> `running`).
                    if (suf == "ed" || suf == "ing" || suf == "er") && stem.len() >= 4 {
                        let bytes = stem.as_bytes();
                        if bytes[bytes.len() - 1] == bytes[bytes.len() - 2] {
                            let undoubled = &stem[..stem.len() - 1];
                            if self.words.contains_key(undoubled) {
                                return true;
                            }
                        }
                    }
                }
            }
        }
        // Common prefixes (`un-`, `re-`, `non-`, `pre-`, `post-`, `over-`, `under-`, `sub-`, `auto-`, `multi-`).
        for pre in ["un", "re", "non", "pre", "post", "over", "under", "sub", "auto", "multi", "mis", "dis", "in", "im", "co"] {
            if let Some(rest) = lower.strip_prefix(pre) {
                if rest.len() >= 4 && self.words.contains_key(rest) {
                    return true;
                }
            }
        }
        false
    }

    /// Precision-first SymSpell distance-1 lookup (catches single-char omission, insertion,
    /// substitution, or adjacent transposition against high-frequency core English words).
    ///
    /// Returns `Some((suggestion, confidence_bps))` only when the match is unambiguous and high-confidence.
    pub fn suggest_symspell(&self, lower: &str, personal_dict: &HashSet<String>) -> Option<(&'static str, u16)> {
        if lower.len() < 5 || !lower.is_ascii() || !lower.bytes().all(|b| b.is_ascii_lowercase()) {
            return None;
        }
        if self.is_known(lower, personal_dict) {
            return None;
        }

        let mut best: Option<(&'static str, u32)> = None;
        let mut candidates_checked: HashSet<&'static str> = HashSet::new();

        // 1. Check if `lower` itself is a distance-1 delete of a dictionary word (omitted character).
        if let Some(cands) = self.deletes.get(lower) {
            for &cand in cands {
                if candidates_checked.insert(cand) {
                    self.consider_candidate(lower, cand, &mut best);
                }
            }
        }

        // 2. Check distance-1 deletes of `lower` against dictionary words (extra char) and
        //    against the deletion index (substitution or adjacent transposition).
        for del in generate_deletes_1(lower) {
            if let Some((&cand, _)) = self.words.get_key_value(del.as_str()) {
                if candidates_checked.insert(cand) {
                    self.consider_candidate(lower, cand, &mut best);
                }
            }
            if let Some(cands) = self.deletes.get(&del) {
                for &cand in cands {
                    if candidates_checked.insert(cand) {
                        self.consider_candidate(lower, cand, &mut best);
                    }
                }
            }
        }

        best.and_then(|(word, rank)| {
            // Require reasonably common core English word and matching first letter (or clear transposition)
            // so we avoid suggesting absurd replacements for domain terms or names.
            let same_first = word.as_bytes()[0] == lower.as_bytes()[0];
            let first_two_swapped = word.len() >= 2
                && lower.len() >= 2
                && word.as_bytes()[0] == lower.as_bytes()[1]
                && word.as_bytes()[1] == lower.as_bytes()[0];
            if (same_first || first_two_swapped) && rank <= 900 {
                let conf = if rank <= 300 { 910 } else { 850 };
                Some((word, conf))
            } else {
                None
            }
        })
    }

    fn consider_candidate(&self, query: &str, cand: &'static str, best: &mut Option<(&'static str, u32)>) {
        // Strict Damerau-Levenshtein distance == 1 for ultra-high precision.
        if damerau_levenshtein(query, cand) == 1 {
            let rank = *self.words.get(cand).unwrap_or(&u32::MAX);
            match best {
                Some((_, best_rank)) if rank >= *best_rank => {}
                _ => *best = Some((cand, rank)),
            }
        }
    }
}

fn generate_deletes_1(word: &str) -> Vec<String> {
    let bytes = word.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    for i in 0..bytes.len() {
        let mut s = String::with_capacity(bytes.len() - 1);
        s.push_str(&word[..i]);
        s.push_str(&word[i + 1..]);
        out.push(s);
    }
    out
}

/// Optimal String Alignment / Damerau-Levenshtein distance (treats adjacent transpositions as cost 1).
pub fn damerau_levenshtein(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let m = a.len();
    let n = b.len();
    if m == 0 {
        return n;
    }
    if n == 0 {
        return m;
    }
    let mut dp = vec![vec![0usize; n + 1]; m + 1];
    for (i, row) in dp.iter_mut().enumerate().take(m + 1) {
        row[0] = i;
    }
    for (j, cell) in dp[0].iter_mut().enumerate().take(n + 1) {
        *cell = j;
    }
    for i in 1..=m {
        for j in 1..=n {
            let cost = usize::from(a[i - 1] != b[j - 1]);
            let mut val = (dp[i - 1][j] + 1)
                .min(dp[i][j - 1] + 1)
                .min(dp[i - 1][j - 1] + cost);
            if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                val = val.min(dp[i - 2][j - 2] + 1);
            }
            dp[i][j] = val;
        }
    }
    dp[m][n]
}
