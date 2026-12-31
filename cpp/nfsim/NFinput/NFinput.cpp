#include "NFinput.hh"
#include "NFinput_fromAst.hh"
#include "NFinput_energy.hh"
#include "../NFcore/compartment.hh"
#include "compartment_size_expression.hh"
#include "parser/ParseBngl.hpp"


#include <algorithm>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <cmath>

#include "compile/energy/DrivenEnergy.hpp"


using namespace NFinput;
using namespace std;
using namespace NFcore;

namespace {
static bool isReverseArrheniusStateDirection(TiXmlElement *rule);
static bool isPairedArrheniusUnbindingDirection(TiXmlElement *rule);

static std::function<double()> makeXmlRateExpression(System *s, const char *expression) {
	if (s == nullptr || expression == nullptr || *expression == '\0') return {};
	const auto parsed = bng::parser::parseExpression(expression);
	for (const auto &dep : parsed.getDependencies()) {
		if (!s->hasParameter(dep)) {
			throw std::invalid_argument("Unknown parameter in NFsim rate expression: " + dep);
		}
	}
	return [parsed, s]() -> double {
		return parsed.evaluate([s](const std::string &dep) {
			return s->getParameter(dep);
		});
	};
}
}



component::component(TemplateMolecule *t, string name)
{
	mt=0;
	uniqueId="";
	symPermutationName="";
	numOfBondsLabel="";
	stateConstraintLabel="";


	this->t=t;
	this->name = name;
}

component::component(MoleculeType *mt, string name)
{
	t=0;
	uniqueId="";
	symPermutationName="";
	numOfBondsLabel="";
	stateConstraintLabel="";

	this->mt=mt;
	this->name = name;
}

component::~component()
{
	t=0;
	mt=0;
}



namespace {

/* Iterates the <Species> or <ReactionRule> children of a list either from the
 * loaded DOM or, when the XML was split by splitStreamedSections(), one
 * element at a time from its byte span in the file.  In streaming mode only
 * the current element's DOM is alive, so peak memory no longer scales with
 * the size of these sections.  Elements are visited in document order in
 * both modes, so parsing is unchanged. */
class XmlChildCursor {
public:
	XmlChildCursor(TiXmlElement *list, const char *childName,
			const string *file, const vector <NFinput::SpeciesSpan> *spans)
		: list_(list), name_(childName), spans_(spans), handle_(0),
		  index_(0), failed_(false), doc_(0) {
		if (spans_ != 0 && file != 0) {
			handle_ = fopen(file->c_str(), "rb");
			if (handle_ == 0) failed_ = true;
		}
	}
	~XmlChildCursor() {
		delete doc_;
		if (handle_ != 0) fclose(handle_);
	}
	bool streaming() const { return spans_ != 0; }
	bool failed() const { return failed_; }
	TiXmlElement *first() {
		if (!streaming()) return list_ == 0 ? 0 : list_->FirstChildElement(name_);
		index_ = 0;
		return load();
	}
	TiXmlElement *next(TiXmlElement *current) {
		if (!streaming()) return current->NextSiblingElement(name_);
		++index_;
		return load();
	}
private:
	TiXmlElement *load() {
		delete doc_;
		doc_ = 0;
		if (failed_ || index_ >= spans_->size()) return 0;
		if (!NFinput::readSpeciesSpan(handle_, (*spans_)[index_], fragment_)) {
			cerr << "Failed to read " << name_ << " block " << index_ << endl;
			failed_ = true;
			return 0;
		}
		doc_ = new TiXmlDocument();
		doc_->SetTabSize(0);
		doc_->Parse(fragment_.c_str());
		if (doc_->Error()) {
			cerr << "Failed to parse " << name_ << " block " << index_ << ": "
			     << doc_->ErrorDesc() << endl;
			failed_ = true;
			return 0;
		}
		TiXmlElement *element = doc_->FirstChildElement(name_);
		if (element == 0) {
			cerr << name_ << " block " << index_ << " had no " << name_
			     << " element." << endl;
			failed_ = true;
		}
		return element;
	}
	TiXmlElement *list_;
	const char *name_;
	const vector <NFinput::SpeciesSpan> *spans_;
	FILE *handle_;
	size_t index_;
	bool failed_;
	TiXmlDocument *doc_;
	string fragment_;
	XmlChildCursor(const XmlChildCursor &);
	XmlChildCursor &operator=(const XmlChildCursor &);
};

bool xmlStreamingEnabled()
{
	static int enabled = -1;
	if (enabled < 0) {
		const char *value = getenv("NFSIM_XML_STREAM");
		enabled = (value != 0 && value[0] == '0') ? 0 : 1;
	}
	return enabled == 1;
}

namespace {

/* Minimal, non-validating reader for one streamed <Species> fragment.
 *
 * The species reader only uses Attribute(), FirstChildElement() and
 * NextSiblingElement().  For fragments made only of elements with quoted
 * attributes and whitespace text, this parser builds the same element tree as
 * TinyXML: element and attribute order, names and (verbatim) values.  It parses
 * the fragment buffer in place and makes no per-node allocations.  Any other
 * construct (entities, comments, processing instructions, CDATA, non-ASCII
 * names, unquoted or duplicate attributes, non-whitespace text, mismatched
 * tags) makes parse() return false, and the cursor then parses the fragment
 * with TinyXML and copies its element tree, so the result is the same in both
 * cases. */
class LiteXmlDocument;

class LiteXmlElement {
public:
	const char *Attribute(const char *attributeName) const;
	LiteXmlElement *FirstChildElement(const char *elementName = nullptr) const;
	LiteXmlElement *NextSiblingElement(const char *elementName = nullptr) const;
	const char *Value() const { return name_; }
	LiteXmlElement *parentElement() const;
private:
	friend class LiteXmlDocument;
	const LiteXmlDocument *doc_;
	const char *name_;
	int parent_;
	int firstChild_;
	int nextSibling_;
	unsigned int attributeBegin_;
	unsigned int attributeCount_;
};

class LiteXmlDocument {
public:
	bool parse(std::string &buffer);
	bool copyFrom(const TiXmlElement *root);
	LiteXmlElement *root() { return nodes_.empty() ? 0 : &nodes_[0]; }
private:
	friend class LiteXmlElement;
	static bool isNameStart(unsigned char c) {
		return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_';
	}
	static bool isNameChar(unsigned char c) {
		return isNameStart(c) || (c >= '0' && c <= '9') || c == '-' || c == '.' || c == ':';
	}
	static bool isSpace(unsigned char c) {
		return c == ' ' || c == '\t' || c == '\n' || c == '\r';
	}
	int addNode(const char *name, int parent);
	vector<LiteXmlElement> nodes_;
	vector<std::pair<const char *, const char *> > attributes_;
	vector<int> lastChild_;
	vector<int> stack_;
	std::string owned_;
};

inline const char *LiteXmlElement::Attribute(const char *attributeName) const
{
	for (unsigned int i = 0; i < attributeCount_; ++i) {
		const std::pair<const char *, const char *> &a =
			doc_->attributes_[attributeBegin_ + i];
		if (std::strcmp(a.first, attributeName) == 0) return a.second;
	}
	return 0;
}

inline LiteXmlElement *LiteXmlElement::FirstChildElement(const char *elementName) const
{
	for (int c = firstChild_; c >= 0; c = doc_->nodes_[c].nextSibling_)
		if (!elementName || std::strcmp(doc_->nodes_[c].name_, elementName) == 0)
			return const_cast<LiteXmlElement *>(&doc_->nodes_[c]);
	return 0;
}

inline LiteXmlElement *LiteXmlElement::NextSiblingElement(const char *elementName) const
{
	for (int c = nextSibling_; c >= 0; c = doc_->nodes_[c].nextSibling_)
		if (!elementName || std::strcmp(doc_->nodes_[c].name_, elementName) == 0)
			return const_cast<LiteXmlElement *>(&doc_->nodes_[c]);
	return 0;
}

inline LiteXmlElement *LiteXmlElement::parentElement() const
{
    return parent_ < 0 ? nullptr : const_cast<LiteXmlElement *>(&doc_->nodes_[parent_]);
}

int LiteXmlDocument::addNode(const char *name, int parent)
{
	LiteXmlElement node;
	node.doc_ = this;
	node.name_ = name;
	node.parent_ = parent;
	node.firstChild_ = -1;
	node.nextSibling_ = -1;
	node.attributeBegin_ = static_cast<unsigned int>(attributes_.size());
	node.attributeCount_ = 0;
	int index = static_cast<int>(nodes_.size());
	nodes_.push_back(node);
	lastChild_.push_back(-1);
	if (parent >= 0) {
		if (lastChild_[parent] < 0) nodes_[parent].firstChild_ = index;
		else nodes_[lastChild_[parent]].nextSibling_ = index;
		lastChild_[parent] = index;
	}
	return index;
}

bool LiteXmlDocument::parse(std::string &buffer)
{
	nodes_.clear(); attributes_.clear(); lastChild_.clear(); stack_.clear();
	char *p = &buffer[0];
	char *end = p + buffer.size();
	bool haveRoot = false;
	while (p < end) {
		if (*p != '<') {
			if (!isSpace(static_cast<unsigned char>(*p))) return false;
			++p;
			continue;
		}
		++p;
		if (p >= end) return false;
		if (*p == '/') {
			++p;
			if (stack_.empty()) return false;
			const char *open = nodes_[stack_.back()].name_;
			std::size_t n = std::strlen(open);
			if (static_cast<std::size_t>(end - p) < n || std::strncmp(p, open, n) != 0) return false;
			p += n;
			if (p < end && isNameChar(static_cast<unsigned char>(*p))) return false;
			while (p < end && isSpace(static_cast<unsigned char>(*p))) ++p;
			if (p >= end || *p != '>') return false;
			++p;
			stack_.pop_back();
			continue;
		}
		if (!isNameStart(static_cast<unsigned char>(*p))) return false;
		if (stack_.empty() && haveRoot) return false;
		char *name = p;
		while (p < end && isNameChar(static_cast<unsigned char>(*p))) ++p;
		if (p >= end) return false;
		char after = *p;
		if (!(isSpace(static_cast<unsigned char>(after)) || after == '>' || after == '/')) return false;
		*p = '\0';
		int parent = stack_.empty() ? -1 : stack_.back();
		int node = addNode(name, parent);
		haveRoot = true;
		bool selfClosing = false;
		char c = after;
		++p;
		for (;;) {
			while (isSpace(static_cast<unsigned char>(c))) {
				if (p >= end) return false;
				c = *p++;
			}
			if (c == '>') break;
			if (c == '/') {
				if (p >= end || *p != '>') return false;
				++p;
				selfClosing = true;
				break;
			}
			if (!isNameStart(static_cast<unsigned char>(c))) return false;
			char *attrName = p - 1;
			while (p < end && isNameChar(static_cast<unsigned char>(*p))) ++p;
			if (p >= end) return false;
			char *attrNameEnd = p;
			while (p < end && isSpace(static_cast<unsigned char>(*p))) ++p;
			if (p >= end || *p != '=') return false;
			*attrNameEnd = '\0';
			++p;
			while (p < end && isSpace(static_cast<unsigned char>(*p))) ++p;
			if (p >= end || (*p != '"' && *p != '\'')) return false;
			char quote = *p++;
			char *value = p;
			while (p < end && *p != quote) {
				if (*p == '&' || *p == '<') return false;
				++p;
			}
			if (p >= end) return false;
			*p = '\0';
			++p;
			LiteXmlElement &element = nodes_[node];
			for (unsigned int i = 0; i < element.attributeCount_; ++i)
				if (std::strcmp(attributes_[element.attributeBegin_ + i].first, attrName) == 0)
					return false;
			attributes_.push_back(std::make_pair(static_cast<const char *>(attrName),
					static_cast<const char *>(value)));
			++element.attributeCount_;
			if (p >= end) return false;
			c = *p++;
			if (!(isSpace(static_cast<unsigned char>(c)) || c == '>' || c == '/')) return false;
		}
		if (!selfClosing) stack_.push_back(node);
	}
	return haveRoot && stack_.empty();
}

bool LiteXmlDocument::copyFrom(const TiXmlElement *root)
{
	nodes_.clear(); attributes_.clear(); lastChild_.clear(); stack_.clear();
	if (root == 0) return false;
	/* Two passes: size the owned string storage first so pointers into it stay
	 * valid, then copy names and values in document order. */
	std::size_t bytes = 0;
	vector<const TiXmlElement *> work(1, root);
	while (!work.empty()) {
		const TiXmlElement *e = work.back(); work.pop_back();
		bytes += std::strlen(e->Value()) + 1;
		for (const TiXmlAttribute *a = e->FirstAttribute(); a; a = a->Next())
			bytes += std::strlen(a->Name()) + std::strlen(a->Value()) + 2;
		for (const TiXmlElement *c = e->FirstChildElement(); c; c = c->NextSiblingElement())
			work.push_back(c);
	}
	owned_.assign(bytes, '\0');
	char *out = &owned_[0];
	auto keep = [&out](const char *text) -> const char * {
		std::size_t n = std::strlen(text);
		std::memcpy(out, text, n);
		out[n] = '\0';
		const char *kept = out;
		out += n + 1;
		return kept;
	};
	vector<std::pair<const TiXmlElement *, int> > order(1, std::make_pair(root, -1));
	while (!order.empty()) {
		std::pair<const TiXmlElement *, int> item = order.back(); order.pop_back();
		int node = addNode(keep(item.first->Value()), item.second);
		for (const TiXmlAttribute *a = item.first->FirstAttribute(); a; a = a->Next()) {
			const char *n = keep(a->Name());
			const char *v = keep(a->Value());
			attributes_.push_back(std::make_pair(n, v));
			++nodes_[node].attributeCount_;
		}
		/* Push children in reverse so they are visited, and linked, in order. */
		vector<const TiXmlElement *> children;
		for (const TiXmlElement *c = item.first->FirstChildElement(); c; c = c->NextSiblingElement())
			children.push_back(c);
		for (std::size_t i = children.size(); i-- > 0;)
			order.push_back(std::make_pair(children[i], node));
	}
	return true;
}

/* Streams one kind of block (<Species> or <ReactionRule>) and exposes each as a
 * LiteXmlElement tree. */
class LiteElementCursor {
public:
	LiteElementCursor(const string *file, const vector <NFinput::SpeciesSpan> *spans,
			const char *rootName)
		: spans_(spans), handle_(0), index_(0), failed_(false), rootName_(rootName) {
		handle_ = fopen(file->c_str(), "rb");
		if (handle_ == 0) failed_ = true;
	}
	~LiteElementCursor() { if (handle_ != 0) fclose(handle_); }
	bool failed() const { return failed_; }
	LiteXmlElement *first() { index_ = 0; return load(); }
	LiteXmlElement *next(LiteXmlElement *) { ++index_; return load(); }
private:
	LiteXmlElement *load() {
		if (failed_ || index_ >= spans_->size()) return 0;
		if (!NFinput::readSpeciesSpan(handle_, (*spans_)[index_], fragment_)) {
			cerr << "Failed to read " << rootName_ << " block " << index_ << endl;
			failed_ = true;
			return 0;
		}
		if (doc_.parse(fragment_)) {
			LiteXmlElement *root = doc_.root();
			if (root != 0 && std::strcmp(root->Value(), rootName_) == 0)
				return root;
		}
		/* Outside the supported subset: parse the original text with TinyXML
		 * (parse() modified the buffer, so read the span again) and copy its
		 * element tree. */
		if (!NFinput::readSpeciesSpan(handle_, (*spans_)[index_], fragment_)) {
			cerr << "Failed to read " << rootName_ << " block " << index_ << endl;
			failed_ = true;
			return 0;
		}
		TiXmlDocument tiny;
		tiny.SetTabSize(0);
		tiny.Parse(fragment_.c_str());
		if (tiny.Error()) {
			cerr << "Failed to parse " << rootName_ << " block " << index_ << ": "
			     << tiny.ErrorDesc() << endl;
			failed_ = true;
			return 0;
		}
		if (!doc_.copyFrom(tiny.FirstChildElement(rootName_))) {
			cerr << rootName_ << " block " << index_ << " had no " << rootName_ << " element." << endl;
			failed_ = true;
			return 0;
		}
		return doc_.root();
	}
	const vector <NFinput::SpeciesSpan> *spans_;
	FILE *handle_;
	size_t index_;
	bool failed_;
	LiteXmlDocument doc_;
	string fragment_;
	LiteElementCursor(const LiteElementCursor &);
	LiteElementCursor &operator=(const LiteElementCursor &);
	const char *rootName_;
};

}

}

namespace {
// BNG writes a component's post-state-change value into the product pattern
// as well as into the StateChange operation.  For an integer component the
// operation's PLUS/MINUS is relative, so the product annotation is not an
// absolute allowed state and cannot be used as a template constraint.  Accept
// it only when the rule has the matching StateChange; the operation remains
// responsible for the actual state change.
static TiXmlElement *parentElement(TiXmlElement *node) {
    return node->Parent() ? node->Parent()->ToElement() : nullptr;
}

static LiteXmlElement *parentElement(LiteXmlElement *node) {
    return node->parentElement();
}

template <class Element>
static bool isRelativeProductStateAnnotation(Element *component,
		MoleculeType *moltype)
{
	if (!component || !moltype || !component->Attribute("id") ||
			!component->Attribute("name") || !component->Attribute("state"))
		return false;
	const string state = component->Attribute("state");
	if (state != "PLUS" && state != "MINUS") return false;
	if (!moltype->isIntegerComponent(string(component->Attribute("name"))))
		return false;

	Element *node = parentElement(component);
	bool inProductPattern = false;
	while (node && string(node->Value()) != "ReactionRule") {
		if (string(node->Value()) == "ProductPattern")
			inProductPattern = true;
		node = parentElement(node);
	}
	if (!node || !inProductPattern) return false;
	Element *rule = node;

	// The StateChange names the reactant site, so find the mapped source of
	// this product component before comparing.
	Element *map = rule->FirstChildElement("Map");
	string sourceSite;
	for (Element *item = map ? map->FirstChildElement("MapItem") : NULL;
			item; item = item->NextSiblingElement("MapItem")) {
		if (item->Attribute("targetID") && item->Attribute("sourceID") &&
				string(item->Attribute("targetID")) == component->Attribute("id")) {
			sourceSite = item->Attribute("sourceID");
			break;
		}
	}
	if (sourceSite.empty()) return false;

	Element *ops = rule->FirstChildElement("ListOfOperations");
	for (Element *op = ops ? ops->FirstChildElement("StateChange") : NULL;
			op; op = op->NextSiblingElement("StateChange")) {
		if (op->Attribute("site") && op->Attribute("finalState") &&
				string(op->Attribute("site")) == sourceSite &&
				string(op->Attribute("finalState")) == state)
			return true;
	}
	return false;
}
}

// Returns true if the molecules listed under pListOfMols are not all joined by
// the pattern's own bonds, as in A().B(). readPattern() links such molecules
// with connectedTo and asks for complex bookkeeping. This makes the same test on
// the XML, so the answer is known before the System is constructed.
template <class Element>
static bool patternIsDisjoint(Element *pListOfMols)
{
	if (pListOfMols == NULL) return false;

	// every molecule starts in its own set; remember which molecule owns each component
	vector <int> setOfMolecule;
	map <string,int> moleculeOfComponent;
	for (Element *pMol = pListOfMols->FirstChildElement("Molecule");
			pMol != NULL; pMol = pMol->NextSiblingElement("Molecule"))
	{
		int molIndex = (int)setOfMolecule.size();
		setOfMolecule.push_back(molIndex);
		Element *pListOfComps = pMol->FirstChildElement("ListOfComponents");
		if (pListOfComps == NULL) continue;
		for (Element *pComp = pListOfComps->FirstChildElement("Component");
				pComp != NULL; pComp = pComp->NextSiblingElement("Component"))
		{
			const char *compId = pComp->Attribute("id");
			if (compId != NULL) moleculeOfComponent[compId] = molIndex;
		}
	}
	if (setOfMolecule.size() < 2) return false;

	// merge the sets of the two molecules at the ends of each bond
	Element *pListOfBonds = pListOfMols->NextSiblingElement("ListOfBonds");
	if (pListOfBonds != NULL)
	{
		for (Element *pBond = pListOfBonds->FirstChildElement("Bond");
				pBond != NULL; pBond = pBond->NextSiblingElement("Bond"))
		{
			const char *site1 = pBond->Attribute("site1");
			const char *site2 = pBond->Attribute("site2");
			if (site1 == NULL || site2 == NULL) continue;
			map <string,int>::iterator mol1 = moleculeOfComponent.find(site1);
			map <string,int>::iterator mol2 = moleculeOfComponent.find(site2);
			if (mol1 == moleculeOfComponent.end() || mol2 == moleculeOfComponent.end()) continue;
			int keep = setOfMolecule[mol1->second];
			int drop = setOfMolecule[mol2->second];
			if (keep == drop) continue;
			for (unsigned int i = 0; i < setOfMolecule.size(); ++i)
				if (setOfMolecule[i] == drop) setOfMolecule[i] = keep;
		}
	}

	for (unsigned int i = 1; i < setOfMolecule.size(); ++i)
		if (setOfMolecule[i] != setOfMolecule[0]) return true;
	return false;
}


// Returns true if any child of pParent with the given tag holds a disjoint pattern.
template <class Element>
static bool anyPatternIsDisjoint(Element *pParent, const char *patternTag)
{
	if (pParent == NULL) return false;
	for (Element *pPattern = pParent->FirstChildElement(patternTag);
			pPattern != NULL; pPattern = pPattern->NextSiblingElement(patternTag))
	{
		if (patternIsDisjoint(pPattern->FirstChildElement("ListOfMolecules"))) return true;
	}
	return false;
}


// Returns true if an observable pattern is marked {MatchOnce} (matchOnce="1").
static bool patternIsMatchOnce(TiXmlElement *pPattern)
{
	const char *moVal = pPattern->Attribute("matchOnce");
	if (moVal == NULL) return false;
	string value = moVal;
	return value == "1" || value == "true" || value == "True";
}


// bngsim: returns true if a reaction rule has a reactant pattern that none of
// its operations names. ReactionClass counts such a pure context reactant once
// per complex, as BNG does, but only while complexes are tracked: without
// bookkeeping it counted each match, so a complex holding the pattern twice
// doubled the rate. An operation names a pattern by its id or by the id of a
// molecule or component inside it, which BNG writes with the pattern's id and
// an underscore in front.
template <class Element>
static bool ruleHasPureContextReactant(Element *pRxnRule)
{
	if (pRxnRule == NULL) return false;
	static const char * const named[] = { "site", "site1", "site2", "id" };
	vector <string> ids;
	Element *pListOfOps = pRxnRule->FirstChildElement("ListOfOperations");
	if (pListOfOps != NULL)
	{
		for (Element *pOp = pListOfOps->FirstChildElement(); pOp != NULL;
				pOp = pOp->NextSiblingElement())
		{
			for (unsigned int a = 0; a < 4; ++a)
			{
				const char *id = pOp->Attribute(named[a]);
				if (id != NULL) ids.push_back(id);
			}
		}
	}
	Element *pListOfReactants = pRxnRule->FirstChildElement("ListOfReactantPatterns");
	if (pListOfReactants == NULL) return false;
	for (Element *pReactant = pListOfReactants->FirstChildElement("ReactantPattern");
			pReactant != NULL; pReactant = pReactant->NextSiblingElement("ReactantPattern"))
	{
		const char *patternId = pReactant->Attribute("id");
		if (patternId == NULL) continue;
		const string own = patternId;
		const string prefix = own + "_";
		bool named_by_an_operation = false;
		for (unsigned int i = 0; i < ids.size() && !named_by_an_operation; ++i)
			named_by_an_operation = ids[i] == own || ids[i].compare(0, prefix.size(), prefix) == 0;
		if (!named_by_an_operation) return true;
	}
	return false;
}


// Returns true if the model holds anything else that makes the reader ask for
// complex bookkeeping while it is loading: a Molecules observable with a
// stoichiometric constraint or a {MatchOnce} pattern, or a disjoint pattern in
// an observable, a reactant pattern or an include/exclude filter.
//
// The reader used to switch bookkeeping on at the point where it met one of
// these, by which time the seed molecules already existed. System::setUsingComplex
// then gave every one of them a complex of its own and left their cached
// useComplex flag false, so the System believed it was tracking complexes that
// were never merged. Complex-scoped local functions were evaluated on single
// molecules as a result, and a model's kinetics changed when such a pattern was
// added to it. Deciding here, before the System is constructed, removes the late
// switch.
//
// Product patterns are deliberately left out. They are never matched against
// molecules, so they cannot need bookkeeping; see readTemplatePattern().
template <class Element>
static bool ruleNeedsComplexBookkeeping(Element *rule)
{
    if (ruleHasPureContextReactant(rule)) return true;
    if (anyPatternIsDisjoint(rule->FirstChildElement("ListOfReactantPatterns"),
            "ReactantPattern")) return true;
    for (const char *tag : {"ListOfExcludeReactants", "ListOfIncludeReactants",
                           "ListOfExcludeProducts", "ListOfIncludeProducts"}) {
        for (auto *filter = rule->FirstChildElement(tag); filter;
                filter = filter->NextSiblingElement(tag)) {
            if (anyPatternIsDisjoint(filter, "Pattern")) return true;
        }
    }
    return false;
}

bool NFinput::modelNeedsComplexBookkeeping(TiXmlElement *model)
{
    auto *observables = model->FirstChildElement("ListOfObservables");
    if (observables) {
        for (auto *observable = observables->FirstChildElement("Observable"); observable;
                observable = observable->NextSiblingElement("Observable")) {
            const char *type = observable->Attribute("type");
            if (type && string(type) == "Species") return true;
            auto *patterns = observable->FirstChildElement("ListOfPatterns");
            if (!patterns) continue;
            for (auto *pattern = patterns->FirstChildElement("Pattern"); pattern;
                    pattern = pattern->NextSiblingElement("Pattern")) {
                if (pattern->Attribute("relation")) return true;
                // counted per complex (issue #163)
                if (patternIsMatchOnce(pattern)) return true;
            }
            if (anyPatternIsDisjoint(patterns, "Pattern")) return true;
        }
    }
    auto *rules = model->FirstChildElement("ListOfReactionRules");
    if (rules) {
        for (auto *rule = rules->FirstChildElement("ReactionRule"); rule;
                rule = rule->NextSiblingElement("ReactionRule")) {
            if (ruleNeedsComplexBookkeeping(rule)) return true;
        }
    }
    return false;
}

// Returns the id of the reactant molecule that owns a component of a rule, or
// an empty string if no reactant molecule does.
template <class Element>
static string reactantMoleculeOfComponent(Element *pRxnRule, const string &compId)
{
	if (pRxnRule == NULL) return "";
	Element *pListOfReactantPatterns = pRxnRule->FirstChildElement("ListOfReactantPatterns");
	if (pListOfReactantPatterns == NULL) return "";
	for (Element *pReactant = pListOfReactantPatterns->FirstChildElement("ReactantPattern");
			pReactant != NULL; pReactant = pReactant->NextSiblingElement("ReactantPattern"))
	{
		Element *pListOfMols = pReactant->FirstChildElement("ListOfMolecules");
		if (pListOfMols == NULL) continue;
		for (Element *pMol = pListOfMols->FirstChildElement("Molecule");
				pMol != NULL; pMol = pMol->NextSiblingElement("Molecule"))
		{
			const char *molId = pMol->Attribute("id");
			Element *pListOfComps = pMol->FirstChildElement("ListOfComponents");
			if (molId == NULL || pListOfComps == NULL) continue;
			for (Element *pComp = pListOfComps->FirstChildElement("Component");
					pComp != NULL; pComp = pComp->NextSiblingElement("Component"))
			{
				const char *id = pComp->Attribute("id");
				if (id != NULL && compId == id) return molId;
			}
		}
	}
	return "";
}


// Follows a reactant molecule through a rule's Map and returns the position,
// among the rule's product patterns, of the one it lands in. Returns -1 if the
// rule deletes the molecule or its Map gives no target, as in XML written by
// old versions of BioNetGen.
template <class Element>
static int productPatternOfReactantMolecule(Element *pRxnRule, const string &molId)
{
	if (pRxnRule == NULL || molId.empty()) return -1;

	string target;
	Element *pMap = pRxnRule->FirstChildElement("Map");
	if (pMap == NULL) return -1;
	for (Element *pItem = pMap->FirstChildElement("MapItem");
			pItem != NULL; pItem = pItem->NextSiblingElement("MapItem"))
	{
		const char *source = pItem->Attribute("sourceID");
		const char *targetId = pItem->Attribute("targetID");
		if (source != NULL && targetId != NULL && molId == source) target = targetId;
	}
	if (target.empty()) return -1;

	Element *pListOfProductPatterns = pRxnRule->FirstChildElement("ListOfProductPatterns");
	if (pListOfProductPatterns == NULL) return -1;
	int index = 0;
	for (Element *pProduct = pListOfProductPatterns->FirstChildElement("ProductPattern");
			pProduct != NULL; pProduct = pProduct->NextSiblingElement("ProductPattern"), ++index)
	{
		Element *pListOfMols = pProduct->FirstChildElement("ListOfMolecules");
		if (pListOfMols == NULL) continue;
		for (Element *pMol = pListOfMols->FirstChildElement("Molecule");
				pMol != NULL; pMol = pMol->NextSiblingElement("Molecule"))
		{
			const char *id = pMol->Attribute("id");
			if (id != NULL && target == id) return index;
		}
	}
	return -1;
}


// Says how a rule writes the two molecules joined by a bond it deletes: in
// different product patterns ("+" between them), in the same one ("." between
// them, or one molecule bonded to itself), or neither. site1 and site2 are the
// component ids from the rule's DeleteBond operation.
//
// This follows each molecule through the rule's Map to the product pattern it
// lands in. It does not rely on the ensureConnected attribute, which older
// versions of BioNetGen do not write. A molecule the rule deletes has no product
// pattern, and such a bond gets no product-side condition.
static const int PRODUCTS_UNKNOWN = 0;
static const int PRODUCTS_SEPARATE = 1;
static const int PRODUCTS_TOGETHER = 2;
template <class Element>
static int deleteBondProductRelation(Element *pRxnRule, const string &site1, const string &site2)
{
	int pattern1 = productPatternOfReactantMolecule(pRxnRule, reactantMoleculeOfComponent(pRxnRule, site1));
	int pattern2 = productPatternOfReactantMolecule(pRxnRule, reactantMoleculeOfComponent(pRxnRule, site2));
	if (pattern1 < 0 || pattern2 < 0) return PRODUCTS_UNKNOWN;
	return (pattern1 != pattern2) ? PRODUCTS_SEPARATE : PRODUCTS_TOGETHER;
}


// A rule that deletes a molecule also deletes every bond that molecule holds, so
// the molecules it was holding together are in the same position as the two
// ends of a deleted bond: where the rule writes "+" between them they must end
// up in different complexes, and where it writes "." they must still be in one.
//
// For the molecule a Delete operation removes, this finds each molecule it is
// bonded to in the reactant pattern that the rule keeps, and records it with the
// TransformationSet together with the product pattern it lands in. Deleted
// molecules bonded to one another get the same cluster number, so that what a
// chain of them leaves behind is judged together.
template <class Element>
static bool recordSurvivorsOfDeletedMolecule(Element *pRxnRule, const string &deletedMolId,
		TransformationSet *ts, map <string,component> &comps)
{
	if (pRxnRule == NULL) return true;

	// every molecule this rule deletes one at a time
	vector <string> deletedMols;
	Element *pListOfOperations = pRxnRule->FirstChildElement("ListOfOperations");
	if (pListOfOperations == NULL) return true;
	for (Element *pDelete = pListOfOperations->FirstChildElement("Delete");
			pDelete != NULL; pDelete = pDelete->NextSiblingElement("Delete"))
	{
		const char *id = pDelete->Attribute("id");
		const char *keyword = pDelete->Attribute("DeleteMolecules");
		if (id != NULL && keyword != NULL && string(keyword) != "0") deletedMols.push_back(id);
	}

	// the reactant pattern that holds the molecule, and its bonds
	Element *pListOfReactantPatterns = pRxnRule->FirstChildElement("ListOfReactantPatterns");
	if (pListOfReactantPatterns == NULL) return true;
	Element *pListOfBonds = NULL;
	for (Element *pReactant = pListOfReactantPatterns->FirstChildElement("ReactantPattern");
			pReactant != NULL && pListOfBonds == NULL; pReactant = pReactant->NextSiblingElement("ReactantPattern"))
	{
		Element *pListOfMols = pReactant->FirstChildElement("ListOfMolecules");
		if (pListOfMols == NULL) continue;
		for (Element *pMol = pListOfMols->FirstChildElement("Molecule");
				pMol != NULL; pMol = pMol->NextSiblingElement("Molecule"))
		{
			const char *id = pMol->Attribute("id");
			if (id != NULL && deletedMolId == id) { pListOfBonds = pListOfMols->NextSiblingElement("ListOfBonds"); break; }
		}
	}
	if (pListOfBonds == NULL) return true;

	// each bond as the pair of molecules it joins
	vector <string> bondMol1, bondMol2;
	for (Element *pBond = pListOfBonds->FirstChildElement("Bond");
			pBond != NULL; pBond = pBond->NextSiblingElement("Bond"))
	{
		const char *site1 = pBond->Attribute("site1");
		const char *site2 = pBond->Attribute("site2");
		if (site1 == NULL || site2 == NULL) continue;
		bondMol1.push_back(reactantMoleculeOfComponent(pRxnRule, site1));
		bondMol2.push_back(reactantMoleculeOfComponent(pRxnRule, site2));
	}

	// the cluster: this molecule and every deleted molecule reachable from it
	// through bonds between deleted molecules. It is numbered by the position
	// of its first member in the rule's list of deleted molecules.
	vector <string> cluster;
	cluster.push_back(deletedMolId);
	for (unsigned int next = 0; next < cluster.size(); ++next)
	{
		for (unsigned int b = 0; b < bondMol1.size(); ++b)
		{
			string other;
			if (bondMol1[b] == cluster[next]) other = bondMol2[b];
			else if (bondMol2[b] == cluster[next]) other = bondMol1[b];
			else continue;
			if (std::find(deletedMols.begin(), deletedMols.end(), other) == deletedMols.end()) continue;
			if (std::find(cluster.begin(), cluster.end(), other) == cluster.end()) cluster.push_back(other);
		}
	}
	int clusterNumber = (int)deletedMols.size();
	for (unsigned int i = 0; i < deletedMols.size(); ++i)
	{
		if (std::find(cluster.begin(), cluster.end(), deletedMols[i]) != cluster.end()) { clusterNumber = (int)i; break; }
	}

	// each molecule this one holds that the rule keeps
	for (unsigned int b = 0; b < bondMol1.size(); ++b)
	{
		string other;
		if (bondMol1[b] == deletedMolId) other = bondMol2[b];
		else if (bondMol2[b] == deletedMolId) other = bondMol1[b];
		else continue;
		if (other == deletedMolId) continue;
		int productPattern = productPatternOfReactantMolecule(pRxnRule, other);
		if (productPattern < 0) continue;

		map <string,component>::iterator survivor = comps.find(other);
		if (survivor == comps.end()) continue;
		if (!ts->addSurvivorOfDeletedMolecule(survivor->second.t, clusterNumber, productPattern)) return false;
	}
	return true;
}


// Returns false if a rule writes two molecules in one product pattern that it
// can never bring into one complex: they come from different reactant patterns,
// or one of them is created by the rule, and no bond the rule adds joins them,
// directly or through other molecules. "A(s~0) + B(a) -> A(s~1).B(a)" is such a
// rule. BioNetGen generates no reactions for it.
//
// Returns true when the Map gives no targets, as in XML written by old versions
// of BioNetGen, because there is then no telling where a molecule comes from.
template <class Element>
static bool productPatternsCanForm(Element *pRxnRule)
{
	if (pRxnRule == NULL) return true;
	Element *pListOfReactantPatterns = pRxnRule->FirstChildElement("ListOfReactantPatterns");
	Element *pListOfProductPatterns = pRxnRule->FirstChildElement("ListOfProductPatterns");
	Element *pMap = pRxnRule->FirstChildElement("Map");
	if (pListOfProductPatterns == NULL || pMap == NULL) return true;

	// Every molecule starts in a group: its reactant pattern, or a group of its
	// own if the rule creates it. A component belongs to its molecule's group.
	map <string,string> groupOfReactantMolecule;
	map <string,string> groupOfComponent;
	if (pListOfReactantPatterns != NULL)
	{
		for (Element *pReactant = pListOfReactantPatterns->FirstChildElement("ReactantPattern");
				pReactant != NULL; pReactant = pReactant->NextSiblingElement("ReactantPattern"))
		{
			const char *patternId = pReactant->Attribute("id");
			Element *pListOfMols = pReactant->FirstChildElement("ListOfMolecules");
			if (patternId == NULL || pListOfMols == NULL) continue;
			for (Element *pMol = pListOfMols->FirstChildElement("Molecule");
					pMol != NULL; pMol = pMol->NextSiblingElement("Molecule"))
			{
				const char *molId = pMol->Attribute("id");
				if (molId == NULL) continue;
				groupOfReactantMolecule[molId] = patternId;
				Element *pListOfComps = pMol->FirstChildElement("ListOfComponents");
				if (pListOfComps == NULL) continue;
				for (Element *pComp = pListOfComps->FirstChildElement("Component");
						pComp != NULL; pComp = pComp->NextSiblingElement("Component"))
				{
					const char *compId = pComp->Attribute("id");
					if (compId != NULL) groupOfComponent[compId] = patternId;
				}
			}
		}
	}

	map <string,string> sourceOfProductMolecule;
	bool mapHasTargets = false;
	for (Element *pItem = pMap->FirstChildElement("MapItem");
			pItem != NULL; pItem = pItem->NextSiblingElement("MapItem"))
	{
		const char *source = pItem->Attribute("sourceID");
		const char *target = pItem->Attribute("targetID");
		if (source == NULL || target == NULL) continue;
		mapHasTargets = true;
		sourceOfProductMolecule[target] = source;
	}
	if (!mapHasTargets && !groupOfReactantMolecule.empty()) return true;

	// the group each product molecule starts in, pattern by pattern
	vector < vector <string> > groupsInPattern;
	for (Element *pProduct = pListOfProductPatterns->FirstChildElement("ProductPattern");
			pProduct != NULL; pProduct = pProduct->NextSiblingElement("ProductPattern"))
	{
		vector <string> groups;
		Element *pListOfMols = pProduct->FirstChildElement("ListOfMolecules");
		if (pListOfMols != NULL)
		{
			for (Element *pMol = pListOfMols->FirstChildElement("Molecule");
					pMol != NULL; pMol = pMol->NextSiblingElement("Molecule"))
			{
				const char *molId = pMol->Attribute("id");
				if (molId == NULL) continue;
				string group = molId;   // created by the rule: a group of its own
				map <string,string>::iterator source = sourceOfProductMolecule.find(molId);
				if (source != sourceOfProductMolecule.end())
				{
					map <string,string>::iterator g = groupOfReactantMolecule.find(source->second);
					if (g == groupOfReactantMolecule.end()) continue;   // nothing to go on
					group = g->second;
				}
				groups.push_back(group);
				Element *pListOfComps = pMol->FirstChildElement("ListOfComponents");
				if (pListOfComps == NULL) continue;
				for (Element *pComp = pListOfComps->FirstChildElement("Component");
						pComp != NULL; pComp = pComp->NextSiblingElement("Component"))
				{
					const char *compId = pComp->Attribute("id");
					if (compId != NULL) groupOfComponent[compId] = group;
				}
			}
		}
		groupsInPattern.push_back(groups);
	}

	// every bond the rule adds merges the groups of the two molecules it joins
	map <string,string> mergedInto;
	Element *pListOfOperations = pRxnRule->FirstChildElement("ListOfOperations");
	if (pListOfOperations != NULL)
	{
		for (Element *pAddBond = pListOfOperations->FirstChildElement("AddBond");
				pAddBond != NULL; pAddBond = pAddBond->NextSiblingElement("AddBond"))
		{
			const char *site1 = pAddBond->Attribute("site1");
			const char *site2 = pAddBond->Attribute("site2");
			if (site1 == NULL || site2 == NULL) continue;
			map <string,string>::iterator g1 = groupOfComponent.find(site1);
			map <string,string>::iterator g2 = groupOfComponent.find(site2);
			if (g1 == groupOfComponent.end() || g2 == groupOfComponent.end()) continue;
			string root1 = g1->second, root2 = g2->second;
			while (mergedInto.find(root1) != mergedInto.end()) root1 = mergedInto[root1];
			while (mergedInto.find(root2) != mergedInto.end()) root2 = mergedInto[root2];
			if (root1 != root2) mergedInto[root2] = root1;
		}
	}

	// the molecules of one product pattern must all be in one merged group
	for (unsigned int p = 0; p < groupsInPattern.size(); ++p)
	{
		string first;
		for (unsigned int m = 0; m < groupsInPattern[p].size(); ++m)
		{
			string root = groupsInPattern[p][m];
			while (mergedInto.find(root) != mergedInto.end()) root = mergedInto[root];
			if (m == 0) first = root;
			else if (root != first) return false;
		}
	}
	return true;
}


// The root of x in a union-find kept as a map from each element to its parent.
static string unionFindRoot(map <string,string> &parent, const string &x)
{
	string root = x;
	while (parent[root] != root) root = parent[root];
	return root;
}


// For a rule with several product patterns, places molecules of its reactant
// patterns in its product patterns (TransformationSet::addProductPlacement), so
// that checkMolecularity() can require "+" between every two product patterns
// and "." within each (#132).
template <class Element>
static bool placeProductPatterns(Element *pRxnRule, map <string,TemplateMolecule *> &reactantTemplates,
		TransformationSet *ts)
{
	if (pRxnRule == NULL || ts->getNumProductPatterns() < 2) return true;
	Element *pListOfReactantPatterns = pRxnRule->FirstChildElement("ListOfReactantPatterns");
	Element *pListOfProductPatterns = pRxnRule->FirstChildElement("ListOfProductPatterns");
	Element *pMap = pRxnRule->FirstChildElement("Map");
	if (pListOfReactantPatterns == NULL || pListOfProductPatterns == NULL || pMap == NULL) return true;

	map <string,int> reactantPatternOfMolecule;
	map <string,string> moleculeOfReactantComponent;
	vector < vector <string> > moleculesOfReactantPattern;
	for (Element *pReactant = pListOfReactantPatterns->FirstChildElement("ReactantPattern");
			pReactant != NULL; pReactant = pReactant->NextSiblingElement("ReactantPattern"))
	{
		vector <string> molecules;
		Element *pListOfMols = pReactant->FirstChildElement("ListOfMolecules");
		for (Element *pMol = pListOfMols ? pListOfMols->FirstChildElement("Molecule") : NULL;
				pMol != NULL; pMol = pMol->NextSiblingElement("Molecule"))
		{
			const char *molId = pMol->Attribute("id");
			if (molId == NULL) continue;
			reactantPatternOfMolecule[molId] = (int)moleculesOfReactantPattern.size();
			molecules.push_back(molId);
			Element *pListOfComps = pMol->FirstChildElement("ListOfComponents");
			for (Element *pComp = pListOfComps ? pListOfComps->FirstChildElement("Component") : NULL;
					pComp != NULL; pComp = pComp->NextSiblingElement("Component"))
			{
				const char *compId = pComp->Attribute("id");
				if (compId != NULL) moleculeOfReactantComponent[compId] = molId;
			}
		}
		moleculesOfReactantPattern.push_back(molecules);
	}

	map <string,string> sourceOfProductMolecule;
	for (Element *pItem = pMap->FirstChildElement("MapItem");
			pItem != NULL; pItem = pItem->NextSiblingElement("MapItem"))
	{
		const char *source = pItem->Attribute("sourceID");
		const char *target = pItem->Attribute("targetID");
		if (source == NULL || target == NULL) continue;
		if (reactantPatternOfMolecule.find(source) == reactantPatternOfMolecule.end()) continue;
		sourceOfProductMolecule[target] = source;
	}
	if (sourceOfProductMolecule.empty()) return true;

	vector <string> productMolecules;
	map <string,int> patternOfProductMolecule;
	map <string,string> moleculeOfProductComponent;
	map <string,string> partParent, groupParent;
	int patternIndex = 0;
	for (Element *pProduct = pListOfProductPatterns->FirstChildElement("ProductPattern");
			pProduct != NULL; pProduct = pProduct->NextSiblingElement("ProductPattern"), ++patternIndex)
	{
		Element *pListOfMols = pProduct->FirstChildElement("ListOfMolecules");
		for (Element *pMol = pListOfMols ? pListOfMols->FirstChildElement("Molecule") : NULL;
				pMol != NULL; pMol = pMol->NextSiblingElement("Molecule"))
		{
			const char *molId = pMol->Attribute("id");
			if (molId == NULL) continue;
			productMolecules.push_back(molId);
			patternOfProductMolecule[molId] = patternIndex;
			partParent[molId] = molId;
			groupParent[molId] = molId;
			Element *pListOfComps = pMol->FirstChildElement("ListOfComponents");
			for (Element *pComp = pListOfComps ? pListOfComps->FirstChildElement("Component") : NULL;
					pComp != NULL; pComp = pComp->NextSiblingElement("Component"))
			{
				const char *compId = pComp->Attribute("id");
				if (compId != NULL) moleculeOfProductComponent[compId] = molId;
			}
		}
		Element *pListOfBonds = pProduct->FirstChildElement("ListOfBonds");
		for (Element *pBond = pListOfBonds ? pListOfBonds->FirstChildElement("Bond") : NULL;
				pBond != NULL; pBond = pBond->NextSiblingElement("Bond"))
		{
			const char *site1 = pBond->Attribute("site1");
			const char *site2 = pBond->Attribute("site2");
			if (site1 == NULL || site2 == NULL) continue;
			map <string,string>::iterator m1 = moleculeOfProductComponent.find(site1);
			map <string,string>::iterator m2 = moleculeOfProductComponent.find(site2);
			if (m1 == moleculeOfProductComponent.end() || m2 == moleculeOfProductComponent.end()) continue;
			string g1 = unionFindRoot(groupParent, m1->second), g2 = unionFindRoot(groupParent, m2->second);
			if (g1 != g2) groupParent[g2] = g1;
			if (sourceOfProductMolecule.count(m1->second) && sourceOfProductMolecule.count(m2->second))
			{
				string p1 = unionFindRoot(partParent, m1->second), p2 = unionFindRoot(partParent, m2->second);
				if (p1 != p2) partParent[p2] = p1;
			}
		}
	}

	set <int> touched;
	Element *pListOfOperations = pRxnRule->FirstChildElement("ListOfOperations");
	for (Element *pOp = pListOfOperations ? pListOfOperations->FirstChildElement() : NULL;
			pOp != NULL; pOp = pOp->NextSiblingElement())
	{
		string op = pOp->Value();
		if (op == "DeleteBond" || op == "AddBond")
		{
			const char *sites[2] = { pOp->Attribute("site1"), pOp->Attribute("site2") };
			for (int k = 0; k < 2; ++k)
			{
				if (sites[k] == NULL) continue;
				map <string,string>::iterator m = moleculeOfReactantComponent.find(sites[k]);
				if (m != moleculeOfReactantComponent.end()) touched.insert(reactantPatternOfMolecule[m->second]);
			}
		}
		else if (op == "Delete")
		{
			const char *id = pOp->Attribute("id");
			if (id == NULL) continue;
			map <string,int>::iterator r = reactantPatternOfMolecule.find(id);
			if (r != reactantPatternOfMolecule.end()) touched.insert(r->second);
		}
	}

	map <string,int> groupNumber;
	set <string> partsDone;
	for (unsigned int m = 0; m < productMolecules.size(); ++m)
	{
		if (!sourceOfProductMolecule.count(productMolecules[m])) continue;
		string part = unionFindRoot(partParent, productMolecules[m]);
		if (!partsDone.insert(part).second) continue;

		vector <string> members;
		set <int> memberPatterns;
		for (unsigned int k = m; k < productMolecules.size(); ++k)
		{
			if (!sourceOfProductMolecule.count(productMolecules[k])) continue;
			if (unionFindRoot(partParent, productMolecules[k]) != part) continue;
			string source = sourceOfProductMolecule[productMolecules[k]];
			members.push_back(source);
			memberPatterns.insert(reactantPatternOfMolecule[source]);
		}
		if (memberPatterns.size() == 1)
		{
			int r = *memberPatterns.begin();
			if (!touched.count(r) && members.size() == moleculesOfReactantPattern[r].size()) continue;
		}

		TemplateMolecule *placedTemplate = NULL;
		for (unsigned int k = 0; k < members.size() && placedTemplate == NULL; ++k)
		{
			map <string,TemplateMolecule *>::iterator t = reactantTemplates.find(members[k]);
			if (t == reactantTemplates.end() || t->second->getMoleculeType()->isPopulationType()) continue;
			if (t->second->getN_mapGenerators() > 0) placedTemplate = t->second;
		}
		if (placedTemplate == NULL) continue;

		string group = unionFindRoot(groupParent, productMolecules[m]);
		if (!groupNumber.count(group))
		{
			int next = (int)groupNumber.size();
			groupNumber[group] = next;
		}
		if (!ts->addProductPlacement(placedTemplate, patternOfProductMolecule[productMolecules[m]], groupNumber[group]))
			return false;
	}
	return true;
}


// A composite rate law that reads reactant_N() reads the count of the rule's
// Nth reactant. A rule with fewer than N reactants has no such count (#151).
static bool refuseReactantCountBeyondRule(System *s, const string &rxnName, const string &functionName,
		TransformationSet *ts)
{
	CompositeFunction *cf = s->getCompositeFunctionByName(functionName);
	if (cf == NULL || cf->getNumOfReactantCounts() <= (int)ts->getNreactants()) return false;
	cerr << "Error!! The rate law of ReactionRule " << rxnName << " uses function '"
	     << functionName << "', which reads reactant_" << cf->getNumOfReactantCounts()
	     << "(), but the rule has " << ts->getNreactants() << " reactant(s)." << endl;
	return true;
}


System * NFinput::initializeFromXML(
		string filename,
		bool blockSameComplexBinding,
		int globalMoleculeLimit,
		bool verbose,
		int &suggestedTraversalLimit,
		bool evaluateComplexScopedLocalFunctions,
		bool connectivityFlag,
		bool buildSpeciesLog,
		bool forceComplexBookkeeping)
{
	if(!verbose) cout<<"reading xml file ("+filename+")  \n\t[";
	if(verbose) cout<<"\tTrying to read xml model specification file: \t\n'"<<filename<<"'"<<endl;


	/* Parse the document without materializing <ListOfSpecies> or
	 * <ListOfReactionRules> as a DOM: chain-encoded models put most of the
	 * file in the species list and indexed models put it in the rules, and
	 * TinyXML holds about ten bytes per byte of XML.  The rest of the document
	 * is parsed as usual; species and rules are then parsed one element at a
	 * time.  Any split failure falls back to the whole-file DOM load.
	 * NFSIM_XML_STREAM=0 forces the whole-file load. */
	string xmlSkeleton;
	vector <SpeciesSpan> speciesSpans;
	vector <SpeciesSpan> ruleSpans;
	bool streamed = xmlStreamingEnabled() &&
		splitStreamedSections(filename, xmlSkeleton, speciesSpans, ruleSpans);
	TiXmlDocument doc;
	bool loadOkay = false;
	if (streamed) {
		doc.SetTabSize(0);
		doc.Parse(xmlSkeleton.c_str());
		loadOkay = !doc.Error();
		string().swap(xmlSkeleton);
		if (!loadOkay) {
			streamed = false;
			speciesSpans.clear();
			ruleSpans.clear();
		}
	}
	if (!loadOkay) {
		doc.Clear();
		doc.SetTabSize(4);
		doc.SetValue(filename.c_str());
		loadOkay = doc.LoadFile(filename.c_str());
	}
	// Arrhenius reverse rules use preceding rule metadata. Keep those
	// rules together in the DOM while other models retain streaming.
	if (streamed && loadOkay) {
		auto *root = doc.RootElement();
		auto *model = root ? root->FirstChildElement("model") : NULL;
		if (model && model->FirstChildElement("ListOfEnergyPatterns")) {
			streamed = false;
			doc.Clear();
			loadOkay = doc.LoadFile(filename.c_str());
		}
	}
	const string *streamFile = streamed ? &filename : 0;
	if (loadOkay)
	{
		if(verbose) cout<<"\t\tread was successful... beginning parse..."<<endl<<endl;

		//First declare our system
		System *s;

		//Read in the root node, which should give us the system's name
		TiXmlHandle hDoc(&doc);
		TiXmlElement *pRoot = hDoc.FirstChildElement().Element();
		TiXmlElement *pModel = pRoot ? pRoot->FirstChildElement("model") : NULL;
		if(!pModel) { cout<<"\tNo 'model' tag found.  Quitting."; return NULL; }

		// Decide on bookkeeping before constructing molecules. Molecularity
		// and model features (species observables, disjoint/MatchOnce/stoichiometric
		// patterns, or pure context reactants) can require it independently.
		bool useComplex = forceComplexBookkeeping || blockSameComplexBinding ||
			modelNeedsComplexBookkeeping(pModel);
		if (!useComplex && streamed) {
			LiteElementCursor rules(streamFile, &ruleSpans, "ReactionRule");
			for (auto *rule = rules.first(); rule; rule = rules.next(rule)) {
				if (ruleNeedsComplexBookkeeping(rule)) {
					useComplex = true;
					break;
				}
			}
		}
		const char *modelId = pModel->Attribute("id");
		s = new System(modelId ? modelId : "nameless", useComplex, globalMoleculeLimit);
		if (verbose) cout << "\tCreating system: " << s->getName() << endl;

		if (pModel->Attribute("NumberPerQuantityUnit")) {
			double npqu = NFutil::convertToDouble(pModel->Attribute("NumberPerQuantityUnit"));
			s->setNumberPerQuantityUnit(npqu);
			if (verbose) cout << "\tNumberPerQuantityUnit = " << npqu << endl;
		}

		// set evaluation of complex-scoped local functions (true or false)
		s->setEvaluateComplexScopedLocalFunctions(evaluateComplexScopedLocalFunctions);


		// set inferring and using reaction connectivity flag
		s->useConnectivityFlag(connectivityFlag);

		// Read the key lists needed for the simulation and make sure they exist...
		TiXmlElement *pListOfParameters = pModel->FirstChildElement("ListOfParameters");
		if(!pListOfParameters) { cout<<"\tNo 'ListOfParameters' tag found.  Quitting."; delete s; return NULL; }
		TiXmlElement *pListOfFunctions = pModel->FirstChildElement("ListOfFunctions");
		//(we do not enforce that functions must exist... yet)  if(!pListOfFunctions) { cout<<"\tNo 'ListOfParameters' tag found.  Quitting."; delete s; return NULL; }
		TiXmlElement *pListOfMoleculeTypes = pListOfParameters->NextSiblingElement("ListOfMoleculeTypes");
		if(!pListOfMoleculeTypes) { cout<<"\tNo 'ListOfMoleculeTypes' tag found.  Quitting."; delete s; return NULL; }
		TiXmlElement *pListOfCompartments = pModel->FirstChildElement("ListOfCompartments");
		TiXmlElement *pListOfSpecies = pListOfMoleculeTypes->NextSiblingElement("ListOfSpecies");
		if(!pListOfSpecies) { cout<<"\tNo 'ListOfSpecies' tag found.  Quitting."; delete s; return NULL; }
		TiXmlElement *pListOfReactionRules = pListOfSpecies->NextSiblingElement("ListOfReactionRules");
		if(!pListOfReactionRules) { cout<<"\tNo 'ListOfReactionRules' tag found.  Quitting."; delete s; return NULL; }
		TiXmlElement *pListOfObservables = pListOfReactionRules->NextSiblingElement("ListOfObservables");
		if(!pListOfObservables) { cout<<"\tNo 'ListOfObservables' tag found.  Quitting."; delete s; return NULL; }


		//Now retrieve the parameters first so compartments can resolve
		//sizeParameter references (#105), and save the parameters in a map.
		if(!verbose) cout<<"-";
		else cout<<"\n\tReading parameter list..."<<endl;
		map<string, double> parameter;
		if(!initParameters(pListOfParameters, s, parameter, verbose))
		{
			cout<<"\n\nI failed at parsing your Parameters.  Check standard error for a report."<<endl;
			if(s!=NULL) delete s;
			return NULL;
		}

		// Parse compartments after parameters so sizeParameter resolves (#105).
		if (pListOfCompartments) {
			if (!initCompartments(pListOfCompartments, s, verbose)) {
				cout << "\n\nI failed at parsing your Compartments. Quitting." << endl;
				if (s != NULL) delete s;
				return NULL;
			}
		}

		/* A sizeParameter written by BNG3 XML must name a real System
		 * parameter; otherwise later updates would silently leave the volume
		 * stale. */
		for (const auto& entry : s->getCompartments()) {
			const string& tracked = entry.second->getSizeParameterName();
			if (!tracked.empty() && !s->hasParameter(tracked)) {
				cerr << "Error: compartment '" << entry.first
					 << "' refers to unknown size parameter '" << tracked << "'." << endl;
				delete s;
				return NULL;
			}
		}

		if(!verbose) cout<<"-";
		else cout<<"\n\tReading list of MoleculeTypes..."<<endl;
		map<string,int> allowedStates;
		if(!initMoleculeTypes(pListOfMoleculeTypes, s, allowedStates, verbose))
		{
			cout<<"\n\nI failed at parsing your MoleculeTypes.  Check standard error for a report."<<endl;
			if(s!=NULL) delete s;
			return NULL;
		}


		if(!verbose) cout<<"-";
		else cout<<"\n\tReading list of Species..."<<endl;
		// AS2023 - initialize log string, get the starting species
		string logstr="";
		logstr = initStartSpecies(pListOfSpecies, s, parameter, allowedStates, verbose,
				streamFile, streamed ? &speciesSpans : 0, buildSpeciesLog);
		// AS2023 - an empty log is a failed initStartSpecies call now
		if(logstr.empty())
		{
			cout<<"\n\nI failed at parsing your species.  Check standard error for a report."<<endl;
			if(s!=NULL) delete s;
			return NULL;
		}
		// AS2023 - store the species log for later writing
		s->setSpeciesLog(logstr);

		if(!verbose) cout<<"-";
		else cout<<"\n\tReading list of Observables..."<<endl;
		if(!initObservables(pListOfObservables, s, parameter, allowedStates, verbose, suggestedTraversalLimit))
		{
			cout<<"\n\nI failed at parsing your observables.  Check standard error for a report."<<endl;
			if(s!=NULL) delete s;
			return NULL;
		}



		if(!verbose) cout<<"-";
		else if(pListOfFunctions) cout<<"\n\tReading list of Functions..."<<endl;
		if(pListOfFunctions)
		{
			if(!initFunctions(pListOfFunctions, s, parameter, pListOfObservables,allowedStates,verbose)) {
				cout<<"\n\nI failed at parsing your Global Functions.  Check standard error for a report."<<endl;
				if(s!=NULL) delete s;
				return NULL;
			}
		}



		//We have to read reactionRules AFTER observables because sometimes reactions
		//might depend on some observable...
		if(!verbose) cout<<"-";
		else cout<<"\n\tReading list of Reaction Rules..."<<endl;

		// Parse energy patterns for eBNGL support (must come before reaction rules)
		if (!NFinput::parseEnergyPatterns(pModel, s, parameter, verbose)) {
			cerr << "Error parsing energy patterns. Quitting." << endl;
			delete s;
			return NULL;
		}

		/* Product templates are only read by connectivity inference, and the
		 * connectivity flag is already set on this System. */
		if(!initReactionRules(pListOfReactionRules, s, parameter, allowedStates, blockSameComplexBinding, verbose, suggestedTraversalLimit,
				streamFile, streamed ? &ruleSpans : 0, connectivityFlag))
		{
			cout<<"\n\nI failed at parsing your reaction rules.  Check standard error for a report."<<endl;
			if(s!=NULL) delete s;
			return NULL;
		}

		/////////////////////////////////////////
		// Parse is finally over!  Now we just have to take care of some final details.

		//Finish up the output message
		if(!verbose) cout<<"-]\n";

		//We no longer prepare the simulation here!  You have to do it yourself

		return s;
	}
	else
	{
		cout<<"\nError reading the file.  I could not find / open it, or it is not valid xml."<<endl;
	}


	return 0;
}




bool NFinput::initCompartments(TiXmlElement *pListOfCompartments, System *s, bool verbose)
{
	if (!pListOfCompartments) return true;
	if (verbose) cout << "\n\tReading compartment list..." << endl;

	TiXmlElement *pCompElement;
	map<string, string> parentMap;

	for (pCompElement = pListOfCompartments->FirstChildElement();
		 pCompElement != 0; pCompElement = pCompElement->NextSiblingElement())
	{
		string tagName = pCompElement->Value();
		if (tagName != "compartment" && tagName != "Compartment") continue;

		if (!pCompElement->Attribute("id")) {
			cerr << "\t\t!!A Compartment is missing the 'id' attribute! Quitting." << endl;
			return false;
		}
		string id = pCompElement->Attribute("id");

		// Get other attributes
		int spatialDimensions = 3;
		if (pCompElement->Attribute("spatialDimensions"))
			spatialDimensions = NFutil::convertToInt(pCompElement->Attribute("spatialDimensions"));
		else if (pCompElement->Attribute("dimension"))
			spatialDimensions = NFutil::convertToInt(pCompElement->Attribute("dimension"));

		double size = 1.0;
		if (pCompElement->Attribute("size"))
			size = NFutil::convertToDouble(pCompElement->Attribute("size"));

		Compartment *c = new Compartment(id, spatialDimensions, size);
		s->addCompartment(c);
		if (pCompElement->Attribute("sizeParameter") &&
			!s->setCompartmentSizeParameter(id, pCompElement->Attribute("sizeParameter"))) {
			return false;
		} else if (pCompElement->Attribute("sizeExpression")) {
			/* BNG3 writes a general arithmetic volume expression here; the
			 * numeric size attribute is only a snapshot.  Re-evaluate it on
			 * update so a change to any referenced parameter refreshes the
			 * compartment instead of leaving the load-time value stale. */
			const std::string expressionText = pCompElement->Attribute("sizeExpression");
			try {
				const auto expression = bng::parser::parseExpression(expressionText);
				c->setSizeExpression(makeCompartmentSizeExpression(expression));
			} catch (const std::exception &e) {
				cerr << "Error: compartment '" << id
					 << "' has an invalid sizeExpression '" << expressionText
					 << "': " << e.what() << endl;
				return false;
			}
		}

		// Record outside compartment for second pass
		if (pCompElement->Attribute("outside")) {
			parentMap[id] = pCompElement->Attribute("outside");
		}
	}

	// Second pass to set parent (outside) pointers
	map<string, string>::iterator it;
	for (it = parentMap.begin(); it != parentMap.end(); ++it) {
		Compartment *child = s->getCompartment(it->first);
		Compartment *parent = s->getCompartment(it->second);
		if (child && parent) {
			child->setParent(parent);
		} else if (child) {
			cerr << "\t\t!!Warning: Compartment '" << it->first << "' refers to unknown outside compartment '" << it->second << "'." << endl;
		}
	}

	return true;
}


bool NFinput::initParameters(TiXmlElement *pListOfParameters, System *s, map <string,double> &parameter, bool verbose)
{
	try {
		//Loop through all the parameter elements
		TiXmlElement *pParamElement;
		for ( pParamElement = pListOfParameters->FirstChildElement("Parameter");
				pParamElement != 0; pParamElement = pParamElement->NextSiblingElement("Parameter"))
		{

			//Try to extract out the parameter name
			string paramName;
			if(!pParamElement->Attribute("id")) {
				cerr<<"\t\t!!A Parameter is undefined! It is missing the 'id' attribute!  Quitting.\n";
				return false;
			} else {
				paramName = pParamElement->Attribute("id");
			}

			//Try to parse the value of the parameter
			string paramValue;
			if(!pParamElement->Attribute("value")) {
				cerr<<"\t\t!!A Parameter '"<<paramName<<"' does not have the 'value' attribute defined! Quitting.\n";
				return false;
			} else {
				paramValue = pParamElement->Attribute("value");
			}

			//See if we can get the parameter value into a double
			double d = 0;
			try {
				d = NFutil::convertToDouble(paramValue);
			} catch (std::runtime_error e) {
				cerr<<"I couldn't understand your parameter: "<<paramName<<endl;
				cerr<<e.what()<<endl;
				return false;
			}

			// Make sure we haven't tried to add this parameter before
			if(parameter.find(paramName)!=parameter.end()) {
				cerr<<"You tried to define the parameter '"+paramName+"' more than once.  I think"<<endl;
				cerr<<"you made a mistake.  I'll forgive you, but I'm quitting now."<<endl;
				return false;
			}

			//Save the parameter into our parameter map
			parameter[paramName]=d;
			s->addParameter(paramName,d);
			if (pParamElement->Attribute("expr")) {
				const string exprText = pParamElement->Attribute("expr");
				bool isPlainNumber = false;
				try {
					(void)NFutil::convertToDouble(exprText);
					isPlainNumber = true;
				} catch (...) {}
				if (!isPlainNumber && !exprText.empty()) {
					s->addDerivedParameter(paramName, [exprText](const map<string, double>& params) -> double {
						map<string, double> mutableParams = params;
						try { return NFinput::evaluateEnergyExpression(exprText, mutableParams); }
						catch (...) { return std::numeric_limits<double>::quiet_NaN(); }
					});
				}
			}
			if(verbose) cout<<"\t\t Identified parameter:\t"<<paramName<<"\tValue:"<<d<<endl;
		}
		return true;
	} catch (...) {
		cerr<<"Undefined exception thrown while parsing the parameters."<<endl;
		return false;
	}
	return false;
}













/**
 *
 * The strategy is to look at one MoleculeType at a time, make sure that moleculeType contains
 * valid information, then, and only then, create it.
 *
 *
 */
bool NFinput::initMoleculeTypes(
		TiXmlElement * pListOfMoleculeTypes,
		System * s,
		map<string,int> &allowedStates,
		bool verbose)
{
	try {
		vector <string> compLabels;
		vector <string> defaultCompState;
		vector <vector <string> > possibleComponentStates;
		vector <vector <string> > identicalComponents;
		vector <bool> isIntegerComponent;
		//Organized as each vector in this vector contains the set of names of components that are identical

		vector <int> firstSymSiteToAppend;  //If we find a symmetric component, we should go
		                                    //back and name append a '1' to the name.

		//Loop through the MoleculeType tags...
		TiXmlElement *pMoTypeEl;
		for ( pMoTypeEl = pListOfMoleculeTypes->FirstChildElement("MoleculeType"); pMoTypeEl != 0; pMoTypeEl = pMoTypeEl->NextSiblingElement("MoleculeType"))
		{
			//Check if MoleculeType tag has a name...
			if(!pMoTypeEl->Attribute("id")) {
				cerr<<"!!!Error:  MoleculeType tag must contain the id attribute.  Quitting."<<endl;
				return false;
			}

			//Read in the MoleculeType Name
			string typeName = pMoTypeEl->Attribute("id");

			//Make sure the name isn't null & output a message if needed
			string lowerCaseTypeName = "";
			lowerCaseTypeName.reserve(typeName.size());
			std::transform(typeName.begin(),typeName.end(),lowerCaseTypeName.begin(),::tolower);
			if(typeName.compare("null")==0 || typeName.compare("trash")==0){
				if(verbose) cout<<"\t\tSkipping Moleculetype of name: '" + typeName + "'"<<endl;
				continue;
			}
			if(verbose) cout<<"\t\tReading and Creating MoleculeType: "+typeName+"(";


			//Check for population flag  --justin
			bool isPopulation = false;
			if ( pMoTypeEl->Attribute("population") )
			{
				string popFlag = pMoTypeEl->Attribute("population");
				if( popFlag.compare("1") == 0 )
				{
					isPopulation = true;
					if(verbose) cout << "\t\tTreating molecule type '" << typeName << "' as a population" << endl;
				}
			}

			//Get the list of components in the moleculeType
			TiXmlElement *pListOfComp = pMoTypeEl->FirstChildElement("ListOfComponentTypes");
			if(pListOfComp)
			{
				if ( isPopulation )
				{   // Populations aren't allowed to have components!  --Justin
					cerr<<"!!!Error:  Population type " << typeName << " is not allowed to have components! Quitting." << endl;
					return false;
				}

				//Loop through the list of components
				TiXmlElement *pComp;
				for ( pComp = pListOfComp->FirstChildElement("ComponentType"); pComp != 0; pComp = pComp->NextSiblingElement("ComponentType"))
				{
					//Check again for errors by making sure the component has a name
					if(!pComp->Attribute("id")) {
						if(verbose) cout<<" ?? ...\n";
						cerr<<"!!!Error:  ComponentType tag in MoleculeType: '" + typeName + "' must contain the id attribute.  Quitting."<<endl;
						return false;
					}

					//Read in the component name and output its value
					string compName = pComp->Attribute("id");
					if(verbose) {
						if(compLabels.size()!=0) cout<<","+compName; else cout<<compName;
					}

					//First check if the component Name already exists, if so, we gotta do more!
					//This means that one of the sites are symmetric, so we must handle it correctly
					int pos=0;
					for(vector<string>::iterator it = compLabels.begin(); it != compLabels.end(); ++it,++pos ) {

						if((*it)==compName) {
							bool shouldAdd = true;
							for(unsigned int k=0; k<firstSymSiteToAppend.size(); k++) {
								if(firstSymSiteToAppend.at(k)==pos) { shouldAdd=false; break; }
							}
							if(shouldAdd) firstSymSiteToAppend.push_back(pos);


							string newCompName = compName;
							string num="0"; bool matchedSiteName=false;
							unsigned int identCompSize = identicalComponents.size();
							for(unsigned int is=0; is<identCompSize; is++)
							{
								if(identicalComponents.at(is).at(0)==(compName+"1"))
								{
									unsigned int lastIndex = identicalComponents.at(is).size();
									std::stringstream lastIndexStream; lastIndexStream << lastIndex+1;
									num = lastIndexStream.str();
									//cout<<"identified num = "<<num<<endl;
									newCompName = compName+num;
									identicalComponents.at(is).push_back(newCompName);
									matchedSiteName = true;
								}
							}
							if(!matchedSiteName) {  // We have to handle the first matched site differently
								num="2";
								newCompName = compName+num;
								vector <string> v;
								v.push_back(compName+"1");
								v.push_back(newCompName);
								identicalComponents.push_back(v);
							}
							compName = newCompName;
							//cout<<"giving name: "<<compName<<endl;
							break;
						}
					}


					compLabels.push_back(compName);

					bool isIntegerState=false;

					//Take a look at the list of allowed states - this is where we determine if the component
					//site should be an integer state or a string
					vector <string> possibleStateNames;
					TiXmlElement *pListOfAllowedStates = pComp->FirstChildElement("ListOfAllowedStates");
					if(pListOfAllowedStates)
					{

						// First, loop through all the allowed states to determine if we need to parse this as an
						// integer site or a string site, by counting up the number of sting or integer sites
						int stringComponentNameCount = 0;
						int intComponentNameCount = 0;  int maxStateValue = -1;
						bool throwStateValLessThanZeroError = false;
						int plusMinusComponentNameCount = 0;

						TiXmlElement *pAlStates=0;
						for ( pAlStates = pListOfAllowedStates->FirstChildElement("AllowedState"); pAlStates != 0; pAlStates = pAlStates->NextSiblingElement("AllowedState"))
						{
							if(!pAlStates->Attribute("id")) {
								cerr<<"!!!Error:  AllowedState tag in ComponentType '"+compName+"' of MoleculeType: '" +
									typeName + "' must contain the id attribute.  Quitting."<<endl;
								return false;
							}

							string aState = pAlStates->Attribute("id");
							try {
								int stateVal= NFutil::convertToInt(aState);
								//Also check now to make sure that stateVal is nonnegative - we don't allow that because
								//of the way states are indexed
								if(stateVal<0) { throwStateValLessThanZeroError = true; }
								if(stateVal>maxStateValue) { maxStateValue = stateVal; }
								intComponentNameCount++;
							} catch (std::runtime_error e) {
								//If we catch an error, than the state value was a string (not an integer) and
								//we should handle as such.
								if(aState!="PLUS" && aState!="MINUS") {
									stringComponentNameCount++;
								}
								else {
									plusMinusComponentNameCount++;
								}
							}
						}


						// If we should parse the states as strings...
						if(stringComponentNameCount>0) {
							if(plusMinusComponentNameCount>0) {
								cerr<<"Warning!! when creating Component '"+compName+"' of MoleculeType: '"+
									typeName +"'.\n  State values are being parsed as a string, and you " +
									"have included 'PLUS' or 'MINUS' as state labels.  In this context, " +
									"'PLUS' and 'MINUS' do NOT increment or decrement the state values.\n" +
									"If you want to increment or decrement an integer state, there can be no " +
									"strings used as component names!  All state values must be integers.  So be careful!" <<endl;
							}

							int allowedStateCount = 0;
							for ( pAlStates = pListOfAllowedStates->FirstChildElement("AllowedState"); pAlStates != 0; pAlStates = pAlStates->NextSiblingElement("AllowedState"))
							{
								string aState = pAlStates->Attribute("id");
								if(allowedStates.find(typeName+"_"+compName+"_"+aState)!=allowedStates.end()) continue;
								allowedStates[typeName+"_"+compName+"_"+aState] = allowedStateCount;
								//cout<<"\nadding allowed state: "<<typeName+"_"+compName+"_"+aState<<" to be "<<allowedStateCount;
								allowedStateCount++;
								possibleStateNames.push_back(aState);
								if(verbose) cout<<"~"<<aState;
							}
							isIntegerState = false;
						}

						// If we should parse as integer states
						else if (intComponentNameCount>0 && stringComponentNameCount==0) {

							//First make sure that all the state values were greater than zero
							if(throwStateValLessThanZeroError || maxStateValue<0) {
								cerr<<"Error when creating Component '"+compName+"' of MoleculeType: '"+
									typeName +"'.\n  State values cannot be negative Integers!" +
									" Check your moleculeTypes."<<endl;
								return false;
							}
							//Second, check that the max state value was less than the limit
							if(maxStateValue>10000) {
								cerr<<"Error when creating Component '"+compName+"' of MoleculeType: '"+
									typeName +"'.\n  State values that are Integers cannot exceed" +
									" a value of 10,000!  Recheck your moleculeTypes."<<endl;
								return false;
							}

							//Finally, we have the max value of our integers, and we know that they are correct!  So
							//Let's build the list of possible state Integer values, and get the heck out of this
							//annoying loop.
							string stateString="";
							for(int sv = 0; sv<=maxStateValue; sv++) {
								stringstream out; out << sv;
								string stateString = out.str();
								allowedStates[typeName+"_"+compName+"_"+stateString] = sv;
								possibleStateNames.push_back(stateString);
							}
							if(verbose) cout<<"~integer[0-"<<maxStateValue<<"]";

							//Now we remember that this is an integer state, and break because we have already
							//created all possible state values for this component
							isIntegerState=true;
						}

						else { /* no possible states... */ }


					}

					//register if the component has an integer state, if so, remember that
					if(isIntegerState) isIntegerComponent.push_back(true);
					else isIntegerComponent.push_back(false);

					//register the possible component states and names, with the default set
					//at the first allowed state given, or "" if no allowed states are provided
					possibleComponentStates.push_back(possibleStateNames);
					if(possibleStateNames.size()>=1) defaultCompState.push_back(possibleStateNames.at(0));
					else defaultCompState.push_back("");
				}
			}
			if(verbose) cout<<")"<<endl;
			if(verbose) {
				// Optimization: Cache size of identicalComponents to avoid repeatedly calling .size()
				// This avoids re-evaluating the size for the loop condition, preventing unnecessary overhead
				unsigned int identicalComponentsSize = identicalComponents.size();
				for(unsigned int is=0; is<identicalComponentsSize; is++)  {
					cout<<"\t\t\t-Identified Equivalent Components: ";
					// Optimization: Cache size of each component vector to avoid calling .size() within the nested loop
					// This improves performance and is a standard C++ optimization practice
					unsigned int componentVecSize = identicalComponents.at(is).size();
					for(unsigned int isvec=0; isvec<componentVecSize; isvec++) {
						cout<<identicalComponents.at(is).at(isvec)<<" ";
					} cout<<endl;
				}
			}



			//Go back and set the first symmetric component label to be 'compName1' so we know
			//immediately that they are symmetric sites (have to add in the possible binding site
			//names as well!
			// Optimization: Cache size of firstSymSiteToAppend to avoid calling .size() within the loop
			unsigned int firstSymSiteToAppendSize = firstSymSiteToAppend.size();
			for(unsigned int k=0; k<firstSymSiteToAppendSize; k++) {
				string originalCompLabel = compLabels.at(firstSymSiteToAppend.at(k));
				compLabels.at(firstSymSiteToAppend.at(k)) = compLabels.at(firstSymSiteToAppend.at(k))+"1";

				string oldKeyStart = typeName+"_"+originalCompLabel+"_";
				//cout<<":::"<<typeName+"_"+originalCompLabel+"1_"<<endl;
				map<string,int>::iterator it;
				for ( it=allowedStates.begin() ; it != allowedStates.end(); it++ ) {
					string mappedKey = (*it).first;
					if(mappedKey.size()<=oldKeyStart.size()) continue;
					//cout<<mappedKey.substr(0,50)<<"  "<<mappedKey.substr(0,oldKeyStart.size())<<endl;

					if(mappedKey.substr(0,oldKeyStart.size())==oldKeyStart) {
						//cout<<"Found!! :"<<mappedKey.substr(0,oldKeyStart.size())<<endl;
						allowedStates[typeName+"_"+originalCompLabel+"1_"+mappedKey.substr(oldKeyStart.size())] = (*it).second;
						//cout<<mappedKey.substr(oldKeyStart.size())<<endl;
					}
				}
			}



			//Create the moleculeType and register any symmetric sites we may have...
			MoleculeType *mt = new MoleculeType(typeName,compLabels,defaultCompState,possibleComponentStates,isIntegerComponent,isPopulation,s);
			mt->addEquivalentComponents(identicalComponents);

			//Finally, clear the states and binding site labels that we read in
			compLabels.clear();
			defaultCompState.clear();
			possibleComponentStates.clear();
			identicalComponents.clear();
			isIntegerComponent.clear();
			firstSymSiteToAppend.clear();
		}

		// prints out allowed state map
		//for ( std::map< string, int, std::less< int > >::const_iterator iter = allowedStates.begin();
		//      iter != allowedStates.end(); ++iter )
		//      cout << iter->first << '\t' << iter->second << '\n';


		//Getting here means we read everything we could successfully
		return true;
	} catch (...) {
		//Uh oh! we got some unknown exception thrown, so we must abort!
		cerr<<"Caught some unknown error when creating MoleculeTypes."<<endl;
		return false;
	}

	return false;
}




// AS2023 - this call can now return a string which is the 
// log of the initial species to be written into the event
// log file eventually
namespace NFinput {
/* The species reader is shared by the DOM path (TiXmlElement) and the
 * streamed path (LiteXmlElement); both expose Attribute(),
 * FirstChildElement() and NextSiblingElement(). */
template <class Element, class Cursor>
static string initStartSpeciesBody(
		Cursor &speciesCursor,
		System * s,
		map <string,double> &parameter,
		map<string,int> &allowedStates,
		bool verbose,
		bool buildSpeciesLog)
{
	////map<string,int>::iterator iter;
	////  for( iter = allowedStates.begin(); iter != allowedStates.end(); iter++ ) {
	////    cout << "state: " << iter->first << ", value: " << iter->second << endl;
	////  }


	try {
		//A vector to hold molecules as we are creating the species
		vector < vector <Molecule *> > molecules;

		//A vector that maps binding site ids into a molecule location in the molecules vector
		//and the name of the binding site
		/* Site-id lookups only (insert, find, clear); hashed maps avoid long
		 * common-prefix string comparisons in large chain species. */
		/* site id -> (component name, index into `molecules`) */
		std::unordered_map <string, std::pair<string, int> > bSiteMapping;

		vector <string> stateName;
		vector <double> stateValue;

		vector<string>::iterator snIter;

		// AS2023 - vectors to keep track of what's going on
		// during initialization of the system
		vector <string> operations;
		vector <int> mgids;
		vector <int> mids;

		//Loop through all the species
		Element *pSpec;
		for ( pSpec = speciesCursor.first(); pSpec != 0; pSpec = speciesCursor.next(pSpec))
		{
			//First get the species name and make sure it exists
			string speciesName;
			if(!pSpec->Attribute("id")) {
				cerr<<"Species tag without a valid 'id' attribute.  Quiting"<<endl;
				// AS2023 - fails now return empty strings
				return "";
			} else {
				speciesName = pSpec->Attribute("id");
			}

			// AS2023 - get the compartment for this species
			Compartment *speciesCompartment = NULL;
			if (pSpec->Attribute("compartment")) {
				string compartmentId = pSpec->Attribute("compartment");
				speciesCompartment = s->getCompartment(compartmentId);
				if (!speciesCompartment) {
					cerr << "!!!Error. Species '" << speciesName << "' refers to unknown compartment '" << compartmentId << "'. Quitting" << endl;
					return "";
				}
			} else {
				speciesCompartment = s->getDefaultCompartment();
			}



			//Get the number of molecules of this species to create
			string specCount;
			if(!pSpec->Attribute("concentration")) {
				cerr<<"Species "<<speciesName<<" does not have a 'concentration' attribute.  Quitting"<<endl;
				// AS2023 - fails now return empty strings
				return "";
			} else {
				specCount = pSpec->Attribute("concentration");
			}

			//Try to parse out the number of this species, or look it up in the parameter map
			double specCountValue = 0.0;
			if (!NFutil::tryConvertToDouble(specCount, specCountValue)) {
				if(parameter.find(specCount)==parameter.end()) {
					cerr<<"Could not find parameter: "<<specCount<<" when creating species "<<speciesName<<". Quitting"<<endl;
					// AS2023 - fails now return empty strings
					return "";
				}
				specCountValue = parameter.find(specCount)->second;
			}

			//Round to the nearest whole number, halves up, as BioNetGen's SSA (run_network)
			//does, so that simulate_nf and simulate({method=>"ssa"}) start from the same
			//counts. NFsim used to truncate (#160).
			if (!std::isfinite(specCountValue) || specCountValue < 0.0) {
				cerr<<"I cannot, in good conscience, make a negative or non-finite number ("<<specCount<<") of species when creating species "<<speciesName<<". Quitting"<<endl;
				return "";
			}
			double specCountRounded = std::round(specCountValue);
			if (specCountRounded > static_cast<double>(INT_MAX)) {
				cerr<<"The amount of species "<<speciesName<<" ("<<specCount<<") is too large. Quitting"<<endl;
				return "";
			}
			int specCountInteger = static_cast<int>(specCountRounded);
			if(specCountRounded != specCountValue) {
				cout<<"Warning: the amount of species ";
				if(pSpec->Attribute("name")) cout<<pSpec->Attribute("name");
				else cout<<speciesName;
				cout<<" ("<<specCount;
				if(parameter.find(specCount)!=parameter.end())
					cout<<" = "<<specCountValue;
				cout<<") is not a whole number; rounded to "<<specCountInteger<<"."<<endl;
			}

			// Parse Fixed attribute
			bool speciesIsFixed = false;
			if (pSpec->Attribute("Fixed")) {
				string fixedVal = pSpec->Attribute("Fixed");
				if (fixedVal == "1") {
					speciesIsFixed = true;
				}
			}

			// Removed this next check!!
			// We need to instantiate a population species, even if it does not
			// currently have a positive species count.  --Justin.
			/*
			// If we're not going to make anything, well, then, don't make anything silly!  Stop here!
			if(specCountInteger==0) {
				if(verbose) cout<<"\t\tNot creating any instances of the Species: "<<speciesName<<" because you said I should make zero of them."<<endl;
				continue;
			}
			*/


			//Make sure we have some molecules in our list of species
			Element *pListOfMol = pSpec->FirstChildElement("ListOfMolecules");
			if(!pListOfMol) {
				cerr<<"Species "<<speciesName<<" contains no molecules!  I think that was a mistake, on your part, so I'm done."<<endl;
				// AS2023 - fails now return empty strings
				return "";
			}


			// Give our users a nice little message...
			if(verbose) cout<<"\t\tCreating "<<specCountInteger<<" instances of the Species: "<<speciesName<<endl;

			/////////////////////////////////////////////////////////////////////////////////////////////////
			// Now loop through the molecules
			bool found_population = false;
			bool found_particle = false;
			Compartment *fixedCompartment = speciesCompartment;
			bool firstMolecule = true;
			Element *pMol;
			for ( pMol = pListOfMol->FirstChildElement("Molecule"); pMol != 0; pMol = pMol->NextSiblingElement("Molecule"))
			{
				// only one molecule per population species!!  --justin
				if ( found_population )
				{
					cerr << "!!!Error.  More than one population molecule when creating species '"
					     << speciesName << "'. Quitting"<<endl;
					// AS2023 - fails now return empty strings
					return "";
				}

				//First get the type of molecule and retrieve the moleculeType object from the system
				string molName, molUid;
				if(!pMol->Attribute("name") || ! pMol->Attribute("id"))  {
					cerr<<"!!!Error.  Invalid 'Molecule' tag found when creating species '"<<speciesName<<"'. Quitting"<<endl;
					// AS2023 - fails now return empty strings
					return "";
				} else {
					molName = pMol->Attribute("name");
					molUid = pMol->Attribute("id");
				}

				// A molecule may override the species-level compartment.  The XML
				// writer emits this for multi-compartment complexes, and preserving
				// it is required for transport rules such as MoveConnected.
				Compartment *moleculeCompartment = speciesCompartment;
				if (pMol->Attribute("compartment")) {
					string compartmentId = pMol->Attribute("compartment");
					moleculeCompartment = s->getCompartment(compartmentId);
					if (!moleculeCompartment) {
						cerr << "!!!Error. Molecule '" << molUid << "' in species '"
						     << speciesName << "' refers to unknown compartment '"
						     << compartmentId << "'. Quitting" << endl;
						return "";
					}
				}
				if (firstMolecule) {
					fixedCompartment = moleculeCompartment;
					firstMolecule = false;
				}

				//Skip anything that is null or trash molecule
				if(molName=="Null" || molName=="NULL" || molName=="null") {
					if(verbose) cout<<"\t\t\tSkipping a null molecule in species declaration"<<endl;
					continue;
				}
				if(molName=="Trash" || molName=="TRASH" || molName=="trash" ) {
					if(verbose) cout<<"\t\t\tSkipping a trash molecule in species declaration"<<endl;
					continue;
				}


				// Identify the moleculeType if we can (note that this call could potentially kill our code if we can't find the type);
				MoleculeType *mt = s->getMoleculeTypeByName(molName);
				if(verbose) cout<<"\t\t\tIncluding Molecule of type: "<<molName<<" with local id: " << molUid<<endl;

				// check if this is a population molecule type  --justin
				if ( mt->isPopulationType() )
					found_population = true;
				else
					found_particle = true;

				// we can't mix populations and agents!  --justin
				if ( found_population  &&  found_particle )
				{
					cerr << "!!!Error.  Found mixed population and agent molecule types when creating species '"
					     << speciesName << "'. Quitting"<<endl;
					// AS2023 - fails now return empty strings
					return "";
				}

				vector <string> usedComponentNames;

				//Loop through the components of the molecule in order to set state values
				Element *pListOfComp = pMol->FirstChildElement("ListOfComponents");
				if(pListOfComp)
				{
					Element *pComp;
					for ( pComp = pListOfComp->FirstChildElement("Component"); pComp != 0; pComp = pComp->NextSiblingElement("Component"))
					{
					
						//Get the basic properties of the component
						string compId,compName,compBondCount;
						if(!pComp->Attribute("id") || !pComp->Attribute("name") || !pComp->Attribute("numberOfBonds")) {
							cerr<<"!!!Error.  Invalid 'Component' tag found when creating '"<<molUid<<"' of species '"<<speciesName<<"'. Quitting"<<endl;
							// AS2023 - fails now return empty strings
							return "";
						} else {
							compId=pComp->Attribute("id");
							compName = pComp->Attribute("name");
							compBondCount = pComp->Attribute("numberOfBonds");
						}

					/*	// Get component index from name (first symmetric component ok),
						// then check if this is an integer component.  --justin
						bool isIntegerComp;
						int compIndex;
						compIndex = mt->getCompIndexFromName(compName);
						isIntegerComp = mt->isIntegerComponent( compIndex );
					*/

						//cout<<" parsing comp: "<<compName<<endl;

						//First, if the site is symmetric, we have to relabel it correctly...
						if(mt->isEquivalentComponent(compName)) {
							//cout<<"is eq"<<endl;
							int *eqCompClass; int n_eqComp;
							mt->getEquivalencyClass(eqCompClass,n_eqComp,compName);


							bool couldPlaceSymComp=false;
							for(int eq=0; eq<n_eqComp;eq++) {
								string eqCompNameToCompare=mt->getComponentName(eqCompClass[eq]);
								//cout<<"comparing to: "<<eqCompNameToCompare<<endl;
								bool foundMatch=false;
								// [optimization] caching size to avoid repeated calls in loop condition
								size_t numUsedComponentNames = usedComponentNames.size();
								for(unsigned int ucn=0;ucn<numUsedComponentNames; ucn++) {
									if(usedComponentNames.at(ucn).compare(eqCompNameToCompare)==0) {
										foundMatch=true; break;
									}
								}
								if(!foundMatch) {
									//cout<<" not used, using."<<endl;
									usedComponentNames.push_back(eqCompNameToCompare);
									compName=eqCompNameToCompare;
									couldPlaceSymComp=true;
									break;
								} else {
									//cout<<" used, moving on."<<endl;
								}
							}
							if(!couldPlaceSymComp) {
								cout<<"Too many symmetric sites specified, when creating species: "<<speciesName<<endl;
								// AS2023 - fails now return empty strings
								return "";
							}
						} else {
							// [optimization] caching size to avoid repeated calls in loop condition
							size_t numUsedComponentNames = usedComponentNames.size();
							bool foundDuplicate = false;
							for(unsigned int ucn=0; ucn<numUsedComponentNames; ucn++) {
								if(usedComponentNames.at(ucn).compare(compName)==0) {
									foundDuplicate = true;
									break;
								}
							}
							if(foundDuplicate) {
								cout<<"Specified the same component multiple times, when creating species: "<<speciesName<<endl;
								// AS2023 - fails now return empty strings
								return "";
							}
							usedComponentNames.push_back(compName);
						}


						//If it is a state, treat it as such
						string compStateValue;
						if(pComp->Attribute("state"))
						{
							//First grab the states value as a string
							compStateValue = pComp->Attribute("state");
							map<string,int>::const_iterator allowedState =
								allowedStates.find(molName+"_"+compName+"_"+compStateValue);
							if(allowedState==allowedStates.end()) {
								cerr<<"You are trying to create a molecule of type '"<<molName<<"', but you gave an "<<endl;
								cerr<<"invalid state! The state you gave was: '"<<compStateValue<<"'.  Quitting now."<<endl;
								// AS2023 - fails now return empty strings
								return "";
							} else {

								//State is a valid allowed state, so push it onto our list
								int stateValueInt = allowedState->second;
								stateName.push_back(compName);
								stateValue.push_back(stateValueInt);
							}
						}


						//finally, we have to add the b site mapping that will let us later
						//easily connect binding sites with the molecules involved
						bSiteMapping[compId] = std::make_pair(compName,
								static_cast<int>(molecules.size()));
					}
				}
				else
				{
					if ( mt->getNumOfComponents() > 0 )	{
						cout<<"!!! warning: no list of components specified for molecule: '"<<molUid<<"' of species '"<<speciesName<<"'"<<endl;
					}
				}
				usedComponentNames.clear();


				//We dont' have to do this anymore, because we handled it earlier!
				//int eqClassCount = mt->getNumOfEquivalencyClasses();
				//int *currentCount = new int[eqClassCount];
				//for(int i=0; i<eqClassCount; i++) { currentCount[i]=1; }
				//string *eqCompNames = mt->getEquivalencyClassCompNames();

				//loop to create the actual molecules of this type
				vector <Molecule *> currentM;
				molecules.push_back(currentM);

				if ( !found_population )
				{
					for(int m=0; m<specCountInteger; m++)
					{
						Molecule *mol = mt->genDefaultMolecule(moleculeCompartment);
						// AS2023 - storing what has been generated, we need both the ID of the 
						// molecule type as well as the global ID that's assigned to the instance
						if (buildSpeciesLog) {
							mids.push_back(mol->getMoleculeType()->getTypeID());
							mgids.push_back(mol->getUniqueID());
						}

						//for(int i=0; i<eqClassCount; i++) { currentCount[i]=1; }

						//Loop through the states and set the ones we need to set
						int k=0;
						for(snIter = stateName.begin(); snIter != stateName.end(); k++, snIter++ )
						{
							//if(mt->isEquivalentComponent((*snIter))) {
							//	int eqNum = mt->getEquivalencyClassNumber((*snIter));
							//	std::stringstream numStream; numStream << currentCount[eqNum];
							//	string postFix = numStream.str();
							//	m->setComponentState((*snIter)+postFix, (int)stateValue.at(k));
							//	currentCount[eqNum]++;
							//} else {
								mol->setComponentState((*snIter), (int)stateValue.at(k));
							//}
							
							// AS2023 - this is here to reduce the number of operations written
							// note that the default molecule starts the component state at the 
							// 0th state so any time we manually set that right after generating
							// a default one, that's a reduntant operation
							if (buildSpeciesLog && (int)stateValue.at(k)!=0) {
								operations.push_back("[\"StateChange\"," + 
								to_string(mol->getUniqueID()) + "," + 
								to_string(mol->getMoleculeType()->getCompIndexFromName((*snIter))) + "," + 
								to_string((int)stateValue.at(k)) + "]");
							}
							
						}

						molecules.at(molecules.size()-1).push_back(mol);
					}
				}
				// handle population case (only create one instance of this molecule type) --Justin
				else
				{
					Molecule *mol = mt->genDefaultMolecule(moleculeCompartment);
					// set population
					mol->setPopulation( specCountInteger );

					//Loop through the states and set the ones we need to set
					int k=0;
					for(snIter = stateName.begin(); snIter != stateName.end(); k++, snIter++ )
						mol->setComponentState((*snIter), (int)stateValue.at(k));

					molecules.at(molecules.size()-1).push_back(mol);

				}

				//delete [] currentCount;

				//Reset the states for the next wave...
				stateName.clear();
				stateValue.clear();
			}


			///////////////////////////////////////////////////////////////
			//Here is where we add the bonds to the molecules in this species
			Element *pListOfBonds = pListOfMol->NextSiblingElement("ListOfBonds");
			if(pListOfBonds)
			{
				// Complain and quit if this is a population species (no bonds allowed!)
				//  --Justin, 4Mar2011
				if ( found_population )
				{
					cerr << "!! Attempt to create illegal bond in population species: "
					     << speciesName << ".  Quitting." << endl;
					// AS2023 - fails now return empty strings
					return "";
				}

				//First get the information on the bonds in the complex
				Element *pBond;
				for ( pBond = pListOfBonds->FirstChildElement("Bond"); pBond != 0; pBond = pBond->NextSiblingElement("Bond"))
				{
					string bondId, bSite1, bSite2;
					if(!pBond->Attribute("id") || !pBond->Attribute("site1") || !pBond->Attribute("site2")) {
						cerr<<"!! Invalid Bond tag for species: "<<speciesName<<".  Quitting."<<endl;
						// AS2023 - fails now return empty strings
						return "";
					} else {
						bondId = pBond->Attribute("id");
						bSite1 = pBond->Attribute("site1");
						bSite2 = pBond->Attribute("site2");
					}
					//cout<<"reading bond "<<bondId<<" which connects "<<bSite1<<" to " <<bSite2<<endl;


					//Get the information on this bond that tells us which molecules to connect
					try {
						auto it_site1 = bSiteMapping.find(bSite1);
						const string &bSiteName1 = it_site1->second.first;
						int bSiteMolIndex1 = it_site1->second.second;
						auto it_site2 = bSiteMapping.find(bSite2);
						const string &bSiteName2 = it_site2->second.first;
						int bSiteMolIndex2 = it_site2->second.second;

						/* Every copy shares the molecule types, so resolve the bound
						 * component indices once (Molecule::bind by name only performs
						 * this lookup before binding by index). */
						int bondComponent1 = specCountInteger > 0
							? molecules.at(bSiteMolIndex1).at(0)->getMoleculeType()->getCompIndexFromName(bSiteName1)
							: -1;
						int bondComponent2 = specCountInteger > 0
							? molecules.at(bSiteMolIndex2).at(0)->getMoleculeType()->getCompIndexFromName(bSiteName2)
							: -1;
						for(int j=0;j<specCountInteger;j++) {
							Molecule::bind( molecules.at(bSiteMolIndex1).at(j),bondComponent1,
											molecules.at(bSiteMolIndex2).at(j),bondComponent2);
							// AS2023 - we keep track of what operations is required to generate the 
							// correct initial state. These are equivalent operations to what happens
							// during actual reactions/events
							if (buildSpeciesLog)
							operations.push_back("[\"AddBond\"," + 
								to_string(molecules.at(bSiteMolIndex1).at(j)->getUniqueID()) + "," + 
								to_string(molecules.at(bSiteMolIndex1).at(j)->getMoleculeType()->getCompIndexFromName(bSiteName1.c_str())) + "," +
								to_string(molecules.at(bSiteMolIndex2).at(j)->getUniqueID()) + "," + 
								to_string(molecules.at(bSiteMolIndex2).at(j)->getMoleculeType()->getCompIndexFromName(bSiteName2.c_str())) + "]");
						}

					} catch (exception& e) {
						cout<<"!!!!Invalid site value for bond: '"<<bondId<<"' when creating species '"<<speciesName<<"'. Quitting"<<endl;
						// AS2023 - fails now return empty strings
						return "";
					}
				}
			}

			// Set the species as fixed if requested
			if (speciesIsFixed) {
				// We expect a single molecule species
				int molCount = 0;
				for (Element *m = pListOfMol->FirstChildElement("Molecule"); m != nullptr; m = m->NextSiblingElement("Molecule")) {
					molCount++;
				}
				Element *pFixedBonds = pListOfMol->NextSiblingElement("ListOfBonds");
				bool fixedHasBond = pFixedBonds && pFixedBonds->FirstChildElement("Bond");
				if (molCount > 1) {
					cerr << "ERROR: Fixed multi-molecule species '" << speciesName
						 << "' is not supported in NFsim. Only single-molecule fixed species are supported." << endl;
					return "";
				} else if (fixedHasBond) {
					cerr << "ERROR: Fixed species '" << speciesName << "'"
						 << (pSpec->Attribute("name") ? string(" (") + pSpec->Attribute("name") + ")" : string())
						 << " has a bond, which is not supported in NFsim."
						 << " Only single-molecule fixed species with no bonds are supported." << endl;
					return "";
				} else if (found_population) {
					cerr << "ERROR: Fixed species '" << speciesName << "'"
						 << (pSpec->Attribute("name") ? string(" (") + pSpec->Attribute("name") + ")" : string())
						 << " is of a population molecule type, which is not supported in NFsim."
						 << " Only fixed species of particle molecule types are supported." << endl;
					return "";
				} else {
					Element *pFirstMol = pListOfMol->FirstChildElement("Molecule");
					if (pFirstMol && pFirstMol->Attribute("name")) {
						string moleculeTypeName = pFirstMol->Attribute("name");
						MoleculeType *mt = s->getMoleculeTypeByName(moleculeTypeName);
						if (mt != nullptr) {
							vector<int> fixedStates(static_cast<size_t>(mt->getNumOfComponents()));
							for (int c = 0; c < mt->getNumOfComponents(); ++c) {
								fixedStates[static_cast<size_t>(c)] = mt->getDefaultComponentState(c);
							}
							if (!molecules.empty() && !molecules.at(0).empty()) {
								for (int c = 0; c < mt->getNumOfComponents(); ++c) {
									fixedStates[static_cast<size_t>(c)] = molecules.at(0).at(0)->getComponentState(c);
								}
							} else {
								Element *pListOfComp = pFirstMol->FirstChildElement("ListOfComponents");
								if (pListOfComp) {
									for (Element *pComp = pListOfComp->FirstChildElement("Component");
									     pComp != nullptr; pComp = pComp->NextSiblingElement("Component")) {
										if (pComp->Attribute("name") && pComp->Attribute("state")) {
											const int compIdx = mt->getCompIndexFromName(pComp->Attribute("name"));
											fixedStates[static_cast<size_t>(compIdx)] =
												mt->getStateValueFromName(compIdx, pComp->Attribute("state"));
										}
									}
								}
							}
							mt->addFixedSpec(specCountInteger, fixedCompartment, fixedStates);
							if (verbose) {
								cout << "\t\tSpecies '" << moleculeTypeName
									 << "' marked as FIXED with count " << specCountInteger << endl;
							}
						}
					}
				}
			}

			//Tidy up and clear the lists for the next species
			vector< vector <Molecule *> >::iterator mIter;
			for(mIter = molecules.begin(); mIter != molecules.end(); mIter++ ) {
				(*mIter).clear();
			}

			molecules.clear();
			bSiteMapping.clear();
		}
		
		if (!buildSpeciesLog) {
			if (speciesCursor.failed())
				return "";
			/* The initial-state block is only written with -rxnlog; a non-empty
			 * value still marks success to the caller. */
			return string("    \"initialState\": {},\n");
		}

		// AS2023 - start initial state block
		string logstr = "    \"initialState\": {\n";
		logstr += "      \"molecule_array\": [\n";
		// cout << "number of molecules: " << mgids.size() << endl;
		if (mgids.size()>0){
			// AS2023 - to add compression we make the full molecule type
			// vector first
			int molec_size = *max_element(mgids.begin(), mgids.end());
			molec_size+=1;
			vector <int> molec_vec;
			for(int isi=0; isi<molec_size; isi++) {
				molec_vec.push_back(-1);
			}
			unsigned int mgidsSize = mgids.size();
			for(unsigned int img=0; img<mgidsSize; img++) {
				molec_vec[mgids[img]] = mids[img];
			}
			// AS2023 - now we use it to compress the initial state vector
			int last_val = molec_vec[0];
			int val_ctr = 1;
			unsigned int molecVecSize = molec_vec.size();
			for(unsigned int ici=1; ici<molecVecSize; ici++) {
				if (molec_vec[ici]!=last_val) {
					logstr += "        [" + to_string(last_val) + "," + to_string(val_ctr) + "],\n";
					last_val = molec_vec[ici];
					val_ctr = 1;
				} else {
					val_ctr += 1;
				}
			}
			logstr += "        [" + to_string(last_val) + "," + to_string(val_ctr) + "]\n";
			// logstr += "        [" + to_string(last_val) + "," + to_string(val_ctr) + "],\n";
			// // AS 2023 
			// logstr.erase(logstr.end()-2, logstr.end());
		}
		logstr += "      ],\n";

		// AS2023
		logstr += "      \"ops\": [\n ";
		int operationsSize = operations.size();
		for(int k=0;k<operationsSize;k++) {
			logstr += "        " + operations[k] + ",\n";
		}
		// AS2023
		// finalize the ops list
		if (operationsSize > 0) {
			logstr.pop_back();
			logstr.pop_back();
			logstr += "\n      ]\n";
		} else {
			// just trim the trailing space if we didn't add any operations
			logstr.pop_back();
			logstr += "]\n";
		}
		logstr += "    },\n";
		

		// s->printAllMoleculeTypes();


		if (speciesCursor.failed())
			return "";

		// AS2023 - If we got here, then we are indeed successful
		// and we are returning the log
		return logstr;
	} catch (...) {
		cerr<<"Caught some unknown error when creating Species."<<endl;
		// AS2023 - fails now return empty strings
		return "";
	}
	// AS2023 - fails now return empty strings
	return "";
}







}

string NFinput::initStartSpecies(
		TiXmlElement * pListOfSpecies,
		System * s,
		map <string,double> &parameter,
		map<string,int> &allowedStates,
		bool verbose,
		const string *streamFile,
		const vector <SpeciesSpan> *streamSpans,
		bool buildSpeciesLog)
{
	if (streamFile != 0 && streamSpans != 0) {
		LiteElementCursor speciesCursor(streamFile, streamSpans, "Species");
		return initStartSpeciesBody<LiteXmlElement>(speciesCursor, s, parameter,
				allowedStates, verbose, buildSpeciesLog);
	}
	XmlChildCursor speciesCursor(pListOfSpecies, "Species", 0, 0);
	return initStartSpeciesBody<TiXmlElement>(speciesCursor, s, parameter,
			allowedStates, verbose, buildSpeciesLog);
}

namespace {

struct LegacyCompositeDOR2 {
	string functionName1;
	string functionName2;
	string argument1;
	string argument2;
};

bool parseLegacyCompositeDOR2(
		CompositeFunction *composite,
		System *system,
		LegacyCompositeDOR2 &result)
{
	if (composite == NULL || system == NULL || composite->getNumOfArgs() != 2) {
		return false;
	}

	bng::ast::Expression expression;
	try {
		expression = bng::parser::parseExpression(composite->getOriginalExpression());
	} catch (...) {
		return false;
	}
	if (expression.kind() != bng::ast::ExpressionKind::Binary ||
			expression.name() != "*" || expression.args().size() != 2) {
		return false;
	}

	const auto parseOperand = [&](const bng::ast::Expression &operand,
								 string &functionName, string &argument) {
		using bng::ast::ExpressionKind;
		if ((operand.kind() != ExpressionKind::Function &&
				operand.kind() != ExpressionKind::ObservableRef) ||
				operand.args().size() != 1 ||
				operand.args().front().kind() != ExpressionKind::Identifier) {
			return false;
		}
		functionName = operand.name();
		argument = operand.args().front().name();
		if (system->getLocalFunctionByName(functionName) == NULL) return false;
		return argument == composite->getArgName(0) ||
			argument == composite->getArgName(1);
	};

	if (!parseOperand(expression.args()[0], result.functionName1, result.argument1) ||
			!parseOperand(expression.args()[1], result.functionName2, result.argument2) ||
			result.argument1 == result.argument2) {
		return false;
	}
	return true;
}

template <class Element>
bool readBareProductFilterMolecule(
		Element *pPattern, string &moleculeName, string &diagnostic)
{
	if (!pPattern || pPattern->Attribute("compartment")) {
		diagnostic = "NFsim product filters support only one bare molecule pattern";
		return false;
	}
	Element *pListOfMolecules = pPattern->FirstChildElement("ListOfMolecules");
	Element *pMolecule = pListOfMolecules
			? pListOfMolecules->FirstChildElement("Molecule") : NULL;
	if (!pMolecule || pMolecule->NextSiblingElement("Molecule") != NULL ||
			!pMolecule->Attribute("name") || pMolecule->Attribute("compartment")) {
		diagnostic = "NFsim product filters support only one bare molecule pattern";
		return false;
	}
	Element *pComponents = pMolecule->FirstChildElement("ListOfComponents");
	if (pComponents && pComponents->FirstChildElement("Component") != NULL) {
		diagnostic = "NFsim product filters support only one bare molecule pattern";
		return false;
	}
	moleculeName = pMolecule->Attribute("name");
	return true;
}

template <class Element>
bool productPatternContainsMolecule(
		Element *pProductPattern, const string &moleculeName)
{
	if (!pProductPattern) return false;
	Element *pListOfMolecules = pProductPattern->FirstChildElement("ListOfMolecules");
	if (!pListOfMolecules) return false;
	for (Element *pMolecule = pListOfMolecules->FirstChildElement("Molecule");
		 pMolecule != NULL;
		 pMolecule = pMolecule->NextSiblingElement("Molecule")) {
		if (pMolecule->Attribute("name") &&
				moleculeName == pMolecule->Attribute("name")) {
			return true;
		}
	}
	return false;
}

template <class Element>
bool validateXmlProductFilters(
		Element *pRxnRule, bool &passes, string &diagnostic)
{
	passes = true;
	Element *pListOfProductPatterns =
			pRxnRule->FirstChildElement("ListOfProductPatterns");
	if (!pListOfProductPatterns) {
		diagnostic = "product filter has no product patterns to inspect";
		return false;
	}

	const char *filterLists[] = {
			"ListOfIncludeProducts", "ListOfExcludeProducts"};
	for (const char *filterListName : filterLists) {
		const bool include = string(filterListName) == "ListOfIncludeProducts";
		for (Element *pFilterList = pRxnRule->FirstChildElement(filterListName);
			 pFilterList != NULL;
			 pFilterList = pFilterList->NextSiblingElement(filterListName)) {
			if (!pFilterList->Attribute("id")) {
				diagnostic = "product filter list has no product pattern id";
				return false;
			}
			const string productPatternId = pFilterList->Attribute("id");
			Element *pProductPattern = NULL;
			for (Element *candidate =
					pListOfProductPatterns->FirstChildElement("ProductPattern");
				 candidate != NULL;
				 candidate = candidate->NextSiblingElement("ProductPattern")) {
				if (candidate->Attribute("id") &&
						productPatternId == candidate->Attribute("id")) {
					pProductPattern = candidate;
					break;
				}
			}
			if (!pProductPattern) {
				diagnostic = "product filter refers to an unknown product pattern";
				return false;
			}

			Element *pFilterPattern = pFilterList->FirstChildElement("Pattern");
			if (!pFilterPattern) {
				diagnostic = "product filter list contains no pattern";
				return false;
			}
			for (; pFilterPattern != NULL;
				 pFilterPattern = pFilterPattern->NextSiblingElement("Pattern")) {
				string moleculeName;
				if (!readBareProductFilterMolecule(
						pFilterPattern, moleculeName, diagnostic)) {
					return false;
				}
				const bool contains = productPatternContainsMolecule(
						pProductPattern, moleculeName);
				if (contains) {
					if (!include) {
						passes = false;
					}
				} else {
					diagnostic =
						"product filter requires dynamic product-complex evaluation "
						"not available on legacy XML fallback";
					return false;
				}
			}
		}
	}
	return true;
}

template <class Element>
bool findReactantComponentState(
		Element *pListOfReactantPatterns, const string &componentId,
		string &state)
{
	if (!pListOfReactantPatterns) return false;
	for (Element *pReactant =
			pListOfReactantPatterns->FirstChildElement("ReactantPattern");
			pReactant != NULL;
			pReactant = pReactant->NextSiblingElement("ReactantPattern")) {
		Element *pListOfMolecules =
				pReactant->FirstChildElement("ListOfMolecules");
		if (!pListOfMolecules) continue;
		for (Element *pMolecule =
				pListOfMolecules->FirstChildElement("Molecule");
				pMolecule != NULL;
				pMolecule = pMolecule->NextSiblingElement("Molecule")) {
			Element *pListOfComponents =
					pMolecule->FirstChildElement("ListOfComponents");
			if (!pListOfComponents) continue;
			for (Element *pComponent =
					pListOfComponents->FirstChildElement("Component");
					pComponent != NULL;
					pComponent = pComponent->NextSiblingElement("Component")) {
				if (pComponent->Attribute("id") &&
						componentId == pComponent->Attribute("id") &&
						pComponent->Attribute("state")) {
					state = pComponent->Attribute("state");
					return true;
				}
			}
		}
	}
	return false;
}

} // namespace

namespace NFinput {
template <class Element>
TemplateMolecule *readPatternT(
		Element * pListOfMol,
		System * s,
		map <string,double>& /*parameter*/,
		map <string,int> &allowedStates,
		string patternName,
		map <string , TemplateMolecule *> &templates,
		map <string, component> &comps,
		map <string, component> &symMap,
		bool verbose,
		int &suggestedTraversalLimit,
		Compartment *defaultCompartment);
template <class Element>
bool readProductMoleculeT(
		Element * pMol,
		System * s,
		map <string,double>& /*parameter*/,
		map<string,int> & allowedStates,
		string patternName,
		vector <MoleculeCreator *> & moleculeCreatorsList,
		map <string, component> & comps,
		vector <Compartment *> & productCompartments,
		bool verbose,
		Compartment *defaultCompartment);
template <class Element>
int readTemplatePatternT(
		Element * pListOfMol,
		System * s,
		map <string,int> &allowedStates,
		string patternName,
		map <string , TemplateMolecule *> &templates,
		map <string, component> &comps,
		map <string, component> &symMap,
		bool verbose,
		Compartment *defaultCompartment);

/* Resolves the species-level compartment of a <Pattern>, <ReactantPattern>,
 * or <ProductPattern> element (emitted by BNG for `@comp:...` patterns).
 * Molecules without an explicit Molecule/@compartment inherit this default,
 * mirroring the direct AST/compiled lowering where an empty per-molecule
 * compartment falls back to the pattern compartment.  Unknown compartment
 * names fail closed.  Explicit per-molecule compartments keep precedence
 * (each TemplateMolecule carries its own compartment, so mixed patterns
 * remain representable). */
template <class Element>
bool resolvePatternDefaultCompartment(
		Element *pPatternElem,
		System *s,
		const string &patternName,
		const string &patternKind,
		Compartment* &defaultCompartment)
{
	defaultCompartment = NULL;
	if (pPatternElem && pPatternElem->Attribute("compartment")) {
		string compartmentId = pPatternElem->Attribute("compartment");
		Compartment *c = s->getCompartment(compartmentId);
		if (!c) {
			cerr << "!!!Error. " << patternKind << " '" << patternName
			     << "' refers to unknown compartment '" << compartmentId << "'. Quitting" << endl;
			return false;
		}
		defaultCompartment = c;
	}
	return true;
}

template <class Element, class Cursor>
static bool initReactionRulesBody(
		Cursor &ruleCursor,
		System * s,
		map <string,double> &parameter,
		map<string,int> &allowedStates,
		bool blockSameComplexBinding,
		bool verbose,
		int &suggestedTraversalLimit,
		bool buildProductTemplates)
{


	try {

		//First, loop through all the rules
		Element *pRxnRule;
		// Use for quick lookup of reaction id for each name
		map <string, int> reaction_name_id_map;
		int reaction_count = 0;
		/* Symmetric permutations can only arise from molecule types that declare
		 * equivalent components.  Without any, the per-rule symmetry scan finds no
		 * symmetric components and generateRxnPermutations() yields the single
		 * empty permutation, so the scan (a full second parse of every reactant
		 * pattern) is skipped. */
		bool hasEquivalentComponents = false;
		for (int mtIndex = 0; mtIndex < s->getNumOfMoleculeTypes(); ++mtIndex) {
			if (s->getMoleculeType(mtIndex)->getNumOfEquivalencyClasses() > 0) {
				hasEquivalentComponents = true;
				break;
			}
		}
		for ( pRxnRule = ruleCursor.first(); pRxnRule != 0; pRxnRule = ruleCursor.next(pRxnRule))
		{
			//First, scan the reaction rule for possible symmetries!!!
			map <string, component> symComps;
			map <string, component> symRxnCenter;

			/* The streamed (LiteXmlElement) path is used only when no molecule type
			 * has equivalent components, so the scan is reachable only with
			 * TinyXML elements. */
			if constexpr (std::is_same<Element, TiXmlElement>::value) {
				if(hasEquivalentComponents && !FindReactionRuleSymmetry(pRxnRule, s,
										parameter,
										allowedStates,
										symComps,
										symRxnCenter,
										verbose)) return false;
			}

			///////////////////////////////////////////////////////////////////////////////////////////////////////////////////
			// Begin with some basic parsing of the rules and reactant patterns
			//cout<<symComps.size()<<"  ----  "<<symRxnCenter.size()<<endl;

			//For each possible permuation of the reaction rule, let us create a separate reaction
			//to keep track of the result...
			vector < map <string,component> > permutations;
			generateRxnPermutations(permutations, symComps, symRxnCenter,verbose);

			unsigned int n_permutations = permutations.size();
			int firstOfRule = s->getNumOfReactions();
			bool anyPermUsedExplicitSymFactor = false;
			bool anyPermHadSymUnbinding = false;
			bool anyPermHadSymBinding = false;
			bool ruleHadTotalRate = false;
			for( unsigned int p=0; p<n_permutations; p++)
			{
				map <string,component> symMap = permutations.at(p);


				//Grab the name of the rule
				string rxnName;
				if(!pRxnRule->Attribute("id")) {
					cerr<<"ReactionRule tag without a valid 'id' attribute.  Quiting"<<endl;
					return false;
				} else {
					rxnName = pRxnRule->Attribute("id");
					if(pRxnRule->Attribute("name")) {
						rxnName = pRxnRule->Attribute("name");
					}

					if(permutations.size()>1) {
						stringstream out; out << (p+1);
						rxnName = rxnName + "_sym" + out.str();
					}
				}
				if(verbose) cout<<"\t\tCreating Reaction Rule: "<<rxnName<<endl;

				// grab symmetry factor, if any..
				bool useSymmetryFactor = false;
				double symmetryFactor = 1.0;
				if (pRxnRule->Attribute("symmetry_factor"))
				{
					try {
						symmetryFactor = NFutil::convertToDouble(pRxnRule->Attribute("symmetry_factor"));
						if (!std::isfinite(symmetryFactor) || !(symmetryFactor > 0.0)) throw std::runtime_error("Symmetry Factor must be a positive finite value!");
						useSymmetryFactor = true;
						if (verbose) cout << "\t\t\tUsing symmetry factor = " << symmetryFactor << endl;
					} catch (std::runtime_error &e1) {
						cerr<<"Error!! Symmetry Factor for ReactionRule "<<rxnName<<" was not set properly.  quitting."<<endl;
						throw std::runtime_error("NFsim XML input error at line 2960");
					}
				}

				//First, read in the template molecules using these data structures
				// maps reactant pattern ids to TemplateMolecule pointers
				map <string,TemplateMolecule *> reactants;
				// maps product pattern ids to TemplateMolecule pointers
				map <string,TemplateMolecule *> products;
				// maps component ids to component objects
				map <string, component> comps;
				// points to TemplateMolecules for Reactants
				vector <TemplateMolecule *> templates;
				vector <Compartment *> reactantCompartments;
				// map reactant ids to positional indexes
				map <string, int> reactantIndexMap;
				// points to TemplateMolecules for AddMoleculeTransforms
				vector <TemplateMolecule *> addmol_templates;



				//  Read in the Reactant Patterns for this rule
				Element *pListOfReactantPatterns = pRxnRule->FirstChildElement("ListOfReactantPatterns");
				if(!pListOfReactantPatterns) {
					cout<<"!!!!!!!!!!!!!!!!!!!!!!!! Warning:: ReactionRule "<<rxnName<<" contains no reactant patterns!"<<endl;
					continue;
				}

					// Check for matchOnce on the reaction rule itself
					bool ruleMatchOnce = false;
					if (pRxnRule->Attribute("matchOnce")) {
						string moVal = pRxnRule->Attribute("matchOnce");
						ruleMatchOnce = (moVal == "1" || moVal == "true" || moVal == "True");
					}

				Element *pReactant;
					vector<bool> matchOnceList;
				for ( pReactant = pListOfReactantPatterns->FirstChildElement("ReactantPattern"); pReactant != 0; pReactant = pReactant->NextSiblingElement("ReactantPattern"))
				{
					const char *reactantName = pReactant->Attribute("id");
					if(!reactantName) {
						cerr<<"Reactant tag in reaction "<<rxnName<<" without a valid 'id' attribute.  Quiting"<<endl;
						return false;
					}
					if(verbose) cout<<"\t\t\tReading Reactant Pattern: "<<reactantName<<endl;

						bool reactantMatchOnce = ruleMatchOnce;
						if (pReactant->Attribute("matchOnce")) {
							string moVal = pReactant->Attribute("matchOnce");
							reactantMatchOnce = (moVal == "1" || moVal == "true" || moVal == "True");
						}
						matchOnceList.push_back(reactantMatchOnce);

					Element *pListOfMols = pReactant->FirstChildElement("ListOfMolecules");
					if(pListOfMols) {
						/* At this point, only the first reactant molecule is sent back as a template - rasi */
						/* A species-level ReactantPattern/@compartment (e.g. `@EC:A()`)
						 * defaults molecules lacking Molecule/@compartment. */
						Compartment *patternCompartment = NULL;
						if (!resolvePatternDefaultCompartment(pReactant, s, string(reactantName), "ReactantPattern", patternCompartment)) return false;
						Compartment *reactantCompartment = patternCompartment;
						if (reactantCompartment == NULL) {
							for (Element *molecule = pListOfMols->FirstChildElement("Molecule"); molecule;
								 molecule = molecule->NextSiblingElement("Molecule")) {
								if (!molecule->Attribute("compartment")) continue;
								Compartment *candidate = s->getCompartment(molecule->Attribute("compartment"));
								if (candidate == NULL) {
									cerr << "Error: reaction " << rxnName << " refers to unknown reactant compartment '"
										 << molecule->Attribute("compartment") << "'." << endl;
									return false;
								}
								if (reactantCompartment == NULL || candidate->getSpatialDimensions() < reactantCompartment->getSpatialDimensions())
									reactantCompartment = candidate;
							}
						}
						reactantCompartments.push_back(reactantCompartment);
						TemplateMolecule *tm = readPatternT(pListOfMols, s, parameter, allowedStates, reactantName, reactants, comps, symMap, verbose, suggestedTraversalLimit, patternCompartment);
						if(tm==NULL) return false;
						templates.push_back(tm);
						reactantIndexMap[string(reactantName)] = templates.size() - 1;
					}
					else {
						cerr<<"Reactant pattern "<<reactantName <<" in reaction "<<rxnName<<" without a valid 'ListOfMolecules'!  Quiting."<<endl;
						return false;
					}
				}

		


					///////////////////////////////////////////////////////////////////////////////////////////////////////////////////
					vector<Compartment*> productCompartments;
					string arrheniusStateComponent;
					string arrheniusStateSiteId;
					string arrheniusStateFrom;
					string arrheniusStateTo;
					MoleculeType *arrheniusStateMoleculeType = NULL;
					int arrheniusStateChangeCount = 0;
					//Read in the list of operations we need to perform in this rule
				Element *pListOfOperations = pRxnRule->FirstChildElement("ListOfOperations");
				if ( !pListOfOperations )
				{
					cout<<"!!!!!!!!!!!!!!!!!!!!!!!! Warning:: ReactionRule "<<rxnName<<" contains no operations!  This rule will do nothing!"<<endl;
					continue;
				}


				//Find new molecule creations before we creating the transformation set!
				// This has to be done first so we know how many extra mappingSets we'll
				// need for new product molecules in the TransformationSet
				//   --Justin, 2May2011

				//As new product molecules are identified, we'll create components and
				// add them to the 'comps' map. THen we'll be able to apply further
				// transformations to the new molecules later on.

				// I'm pretty sure we don't need to worry about symmetry here.
				//   --Justin

				// remember added product ids, to avoid adding something more than once
				vector <string>            addedProductPatterns;
				// remember MoleculeCreator objects
				vector <MoleculeCreator *> moleculeCreatorsList;

				Element *pAdd;
				for ( pAdd = pListOfOperations->FirstChildElement("Add");
						pAdd != 0;  pAdd = pAdd->NextSiblingElement("Add") )
				{

					//Make sure all the information about the state change is here
					string id;       // the full molecule id
					string patt_id;  // the pattern id

					if ( !pAdd->Attribute("id") )
					{
						cerr << "A specified Add operation in ReactionClass: '" << rxnName << "' does not\n"
						     << "have a valid id attribute.  Quitting." << endl;
						return false;
					}

					id = pAdd->Attribute("id");


					//Now make sure we're not adding something twice...
					bool foundAddedPattern = false;
					unsigned int numAddedPatterns = addedProductPatterns.size();
					for ( unsigned int appIndex=0; appIndex<numAddedPatterns; appIndex++ )
					{
						if( addedProductPatterns.at(appIndex).compare(id)==0 )
						{
							foundAddedPattern = true;
							break;
						}
					}
					if ( !foundAddedPattern )
					{
						addedProductPatterns.push_back(id);
					}
					else continue;


					if(verbose) cout<<"\t\t\t***Identified addition of product: "+id+"."<<endl;

					// Some preprocessing of the ID to make sure we are getting the right thing
					//First, check if we are pointing to a molecule - if we are, we have to stop
					//this nonsense! (current BNGL returns add transforms for each molecule, not
					//per the entire pattern...)  [Michael]

					// Pointing to molecules is more general, because we might
					//  want to create a molecule and then bind it to an existing molecule.
					//  And if we need to create an entire species, we create each molecule and
					//  then perform bond operations. Going forward, we should create new molecules
					//  one at a time. --Justin, 2Mar2011

					// Extract pattern substring
					int M_position = id.find("M");
					if ( M_position >= 0 )
					{
						patt_id = id.substr(0,M_position-1);
					}
					else
					{
						cerr << "Error:: ReactionClass " << rxnName << " contains an Add transform\n"
						     << "with id that does not refer to a molecule." << endl;
						return false;
					}


					//Go get the product pattern we need which will specify how to make this new species
					Element *pListOfProductPatterns = pRxnRule->FirstChildElement("ListOfProductPatterns");
					if ( !pListOfProductPatterns )
					{
						cerr << "Error:: ReactionRule " << rxnName << " contains no product patterns,\n"
						     << "but needs at least one to add a molecule creation rule!" << endl;
						return false;
					}

					bool found_mol = false;
					Element * pProduct;
					for ( pProduct = pListOfProductPatterns->FirstChildElement("ProductPattern");
							pProduct != 0; pProduct = pProduct->NextSiblingElement("ProductPattern") )
					{
						//First extract out the product Id
						string productName;
						if( !pProduct->Attribute("id") )
						{
							cerr<<"Product pattern in ReactionRule "+rxnName+" does not have a valid id attribute!"<<endl;
							return false;
						}
						productName = pProduct->Attribute("id");

						// If this isn't the pattern we're looking for, go onto the next pattern
						if ( productName != patt_id ) continue;

						// Species-level ProductPattern/@compartment (e.g. `@EC:A()`)
						// defaults created molecules lacking Molecule/@compartment.
						Compartment *addProductCompartment = NULL;
						if (!resolvePatternDefaultCompartment(pProduct, s, productName, "ProductPattern", addProductCompartment)) return false;

						Element *pListOfMols = pProduct->FirstChildElement("ListOfMolecules");

						if( pListOfMols==NULL )
						{
							cerr << "Reactant product pattern " << productName << " in reaction\n"
							     << rxnName << " without a valid 'ListOfMolecules'!  Quiting." << endl;
							return false;
						}

						Element * pMolecule;
						for ( pMolecule = pListOfMols->FirstChildElement("Molecule");
								pMolecule != 0;  pMolecule = pMolecule->NextSiblingElement("Molecule") )
						{
							//First extract out the molecule Id
							string moleculeName;
							if ( !pMolecule->Attribute("id") )
							{
								cerr << "Product molecule in ReactionRule " << rxnName << " does not\n"
								     << "have a valid id attribute!" << endl;
								return false;
							}

							moleculeName = pMolecule->Attribute("id");

							// Is this the molecule we're looking for?
							if ( moleculeName != id ) continue;


							// This will create templates and components for the product molecule and its sites
							//  (also handles increment population transforms!)
							bool ok = readProductMoleculeT(
									      pMolecule, s, parameter, allowedStates,
										  productName, moleculeCreatorsList,
										  comps, productCompartments, verbose, addProductCompartment );

							if( !ok )
							{
								cerr << "Some problem reading product molecule for Add transform in reaction "
								     << rxnName << "." << endl;
								return false;
							}

							// if we haven't found a problem yet, then we found the right molecule
							//  (even if the molecule is being ignored, like null
							found_mol = true;
							break;
						}
						if (found_mol) break;
					}

					// make sure we found the molecule!
					if ( !found_mol )
					{
						cerr << "Could not find product molecule '" << id << "' referenced in\n"
						     << "Add transform in reaction " << rxnName << "." << endl;
						return false;
					}
				}
				
				//  Read in the Product Patterns for this rule
				Element *pListOfProductPatterns = pRxnRule->FirstChildElement("ListOfProductPatterns");
				if(!pListOfProductPatterns) {
					cout<<"!!!!!!!!!!!!!!!!!!!!!!!! Warning:: ReactionRule "<<rxnName<<" contains no product patterns!"<<endl;
					continue;
				}

				Element *pProduct;
				unsigned int numProductPatterns = 0;
				for ( pProduct = pListOfProductPatterns->FirstChildElement("ProductPattern"); pProduct != 0; pProduct = pProduct->NextSiblingElement("ProductPattern"))
				{
					numProductPatterns++;
					const char *productName = pProduct->Attribute("id");
					if(!productName) {
						cerr<<"Product tag in reaction "<<rxnName<<" without a valid 'id' attribute.  Quiting"<<endl;
						return false;
					}
					if(verbose) cout<<"\t\t\tReading Product Pattern: "<<productName<<endl;

					Element *pListOfMols = pProduct->FirstChildElement("ListOfMolecules");
					if(pListOfMols) {
						/* At this point, only the first reactant molecule is sent back as a template - rasi */
						/* Product templates (and the reactant/product partner links set
						 * from the Map below) are only read by connectivity inference
						 * (-connect); skip building them otherwise. */
						if (buildProductTemplates) {
							Compartment *productPatternCompartment = NULL;
							if (!resolvePatternDefaultCompartment(pProduct, s, string(productName), "ProductPattern", productPatternCompartment)) return false;
							readTemplatePatternT(pListOfMols, s, allowedStates, productName, products, comps, symMap, verbose, productPatternCompartment);
						}
					}
					else {
						cerr<<"Product pattern "<<productName <<" in reaction "<<rxnName<<" without a valid 'ListOfMolecules'!  Quiting."<<endl;
						return false;
					}
				}

				
				// Read in the reactant-product maps for this rule
				// Arvind Rasi Subramaniam
				Element *pListOfMaps = pRxnRule->FirstChildElement("Map");
				if(!pListOfMaps) {
					cout<<"!!!!!!!!!!!!!!!!!!!!!!!! Warning:: ReactionRule "<<rxnName<<" contains no reactant-product maps!"<<endl;
					continue;
				}
				Element *pMap;
				string reactantId, productId;
				for ( pMap = pListOfMaps->FirstChildElement("MapItem"); pMap != 0; pMap = pMap->NextSiblingElement("MapItem"))
				{
					// sourceID and targetID might be absent for molecules being created or degraded
					if ( !pMap->Attribute("sourceID") || !pMap->Attribute("targetID") ) {
						continue;
					}
					reactantId = pMap->Attribute("sourceID");
					productId = pMap->Attribute("targetID");
					if ((reactantId.size() == 0) || (productId.size() == 0)) {
						cerr<<"Map in reaction "<<rxnName<<" without a valid reactant or product ID.  Quiting"<<endl;
						return false;
					}
					// Assign reactant and product template molecules to each
					// other if they exist. Arvind Rasi Subramaniam
					auto reactantIt = reactants.find(reactantId);
					auto productIt = products.find(productId);
					if ((reactantIt != reactants.end()) &&
							(productIt != products.end())) {
						reactantIt->second->setMappedPartner(productIt->second);
						productIt->second->setMappedPartner(reactantIt->second);
					}
				}


				///////////////////////////////////////////////////////////////////////////////////////////////////////////////////
				// Create the TransformationSet so that we can collect all the operations that are specified for this rule
				TransformationSet *ts;
				if ( moleculeCreatorsList.empty() )
				{
					// create transformation set without add molecule transformas
					ts = new TransformationSet(templates);
				}
				else
				{
					// get the templates for added molecules
					vector <MoleculeCreator *>::iterator  mc_iter;
					for ( mc_iter = moleculeCreatorsList.begin();
							mc_iter != moleculeCreatorsList.end();  ++mc_iter )
					{
						addmol_templates.push_back( (*mc_iter)->getTemplateMolecule() );
					}

					// create transformation set with add molecule transforms!
					ts = new TransformationSet( templates, addmol_templates );

					// add molecule creators!
					for ( mc_iter = moleculeCreatorsList.begin();
							mc_iter != moleculeCreatorsList.end();  ++mc_iter )
					{
						if( !ts->addAddMolecule( *mc_iter ) ) return false;
					}
				}

				// Should we use complex bookkeeping?
				ts->setComplexBookkeeping( blockSameComplexBinding );
				ts->setNumProductPatterns(numProductPatterns);

				// A rule that says its products are one complex but never joins them.
				if ( !productPatternsCanForm(pRxnRule) )
				{
					ts->setProductsCannotForm(true);
					cout<<"\nWarning!! ReactionRule "<<rxnName<<" writes molecules in one product pattern that it"<<endl;
					cout<<"never joins by a bond, so they cannot end up in one complex as the rule says."<<endl;
					cout<<"BioNetGen generates no reactions for such a rule.  NFsim will not fire it either,"<<endl;
					cout<<"unless the molecularity checks are turned off with -no-bscb.\n"<<endl;
				}

				// Are we using a symmetry factor?
				if (useSymmetryFactor)
				{
					ts->setSymmetryFactor(symmetryFactor);
				}

				// Parse ListOfExcludeReactants
				// Verified against BNG2 2.9.3 XML output.
				// Format: <ListOfExcludeReactants> contains <Pattern> children directly,
				// with 'id' matching the reactant pattern ID.
				Element *pExcludeReactants;
				for (pExcludeReactants = pRxnRule->FirstChildElement("ListOfExcludeReactants");
					 pExcludeReactants != 0; pExcludeReactants = pExcludeReactants->NextSiblingElement("ListOfExcludeReactants"))
				{
					if (!pExcludeReactants->Attribute("id")) {
						cerr << "Error:: ListOfExcludeReactants in " << rxnName << " has no id attribute!" << endl;
						return false;
					}
					string reactantId = pExcludeReactants->Attribute("id");
					if (reactantIndexMap.find(reactantId) == reactantIndexMap.end()) {
						cerr << "Error:: ListOfExcludeReactants references unknown reactant id " << reactantId << " in reaction " << rxnName << endl;
						return false;
					}
					int reactantIndex = reactantIndexMap[reactantId];

					for (Element *pPat = pExcludeReactants->FirstChildElement("Pattern"); pPat != 0; pPat = pPat->NextSiblingElement("Pattern")) {
						string patternId = pPat->Attribute("id");
						Element *pListOfMols = pPat->FirstChildElement("ListOfMolecules");
						if (pListOfMols) {
							map<string, component> dummyComps, dummySymMap;
							map<string, TemplateMolecule*> dummyTemplates;
							Compartment *filterPatternCompartment = NULL;
							if (!resolvePatternDefaultCompartment(pPat, s, patternId, "Pattern", filterPatternCompartment)) return false;
							TemplateMolecule *tm = readPatternT(pListOfMols, s, parameter, allowedStates, patternId, dummyTemplates, dummyComps, dummySymMap, verbose, suggestedTraversalLimit, filterPatternCompartment);
							if (tm != NULL) {
								ts->addExcludeReactant(reactantIndex, tm, dummyTemplates);
							} else {
								cerr << "Error reading pattern for exclude reactants in reaction " << rxnName << endl;
								return false;
							}
						}
					}
				}

				// Parse ListOfIncludeReactants
				// Verified against BNG2 2.9.3 XML output.
				// Format: <ListOfIncludeReactants> contains <Pattern> children directly,
				// with 'id' matching the reactant pattern ID.
				Element *pIncludeReactants;
				int includeReactantClauseId = 0;
				for (pIncludeReactants = pRxnRule->FirstChildElement("ListOfIncludeReactants");
					 pIncludeReactants != 0; pIncludeReactants = pIncludeReactants->NextSiblingElement("ListOfIncludeReactants"))
				{
					const int clauseId = includeReactantClauseId++;
					if (!pIncludeReactants->Attribute("id")) {
						cerr << "Error:: ListOfIncludeReactants in " << rxnName << " has no id attribute!" << endl;
						return false;
					}
					string reactantId = pIncludeReactants->Attribute("id");
					if (reactantIndexMap.find(reactantId) == reactantIndexMap.end()) {
						cerr << "Error:: ListOfIncludeReactants references unknown reactant id " << reactantId << " in reaction " << rxnName << endl;
						return false;
					}
					int reactantIndex = reactantIndexMap[reactantId];

					for (Element *pPat = pIncludeReactants->FirstChildElement("Pattern"); pPat != 0; pPat = pPat->NextSiblingElement("Pattern")) {
						string patternId = pPat->Attribute("id");
						Element *pListOfMols = pPat->FirstChildElement("ListOfMolecules");
						if (pListOfMols) {
							map<string, component> dummyComps, dummySymMap;
							map<string, TemplateMolecule*> dummyTemplates;
							Compartment *filterPatternCompartment = NULL;
							if (!resolvePatternDefaultCompartment(pPat, s, patternId, "Pattern", filterPatternCompartment)) return false;
							TemplateMolecule *tm = readPatternT(pListOfMols, s, parameter, allowedStates, patternId, dummyTemplates, dummyComps, dummySymMap, verbose, suggestedTraversalLimit, filterPatternCompartment);
							if (tm != NULL) {
								ts->addIncludeReactant(reactantIndex, tm, dummyTemplates, clauseId);
							} else {
								cerr << "Error reading pattern for include reactants in reaction " << rxnName << endl;
								return false;
							}
						}
					}
				}

				// Product-side filters (ListOfExcludeProducts / ListOfIncludeProducts)
				// are parsed below, after operations and product anchors are built.
				//Next extract out the state changes
				Element *pStateChange;
				for ( pStateChange = pListOfOperations->FirstChildElement("StateChange"); pStateChange != 0; pStateChange = pStateChange->NextSiblingElement("StateChange"))
				{
					//Make sure all the information about the state change is here
					string site, finalState;
					if(!pStateChange->Attribute("site") || !pStateChange->Attribute("finalState")) {
						cerr<<"A specified state change operation in ReactionClass: '"+rxnName+"' does not "<<endl;
						cerr<<"have a valid site or finalState attribute.  Quitting."<<endl;
						return false;
					} else {
						site = pStateChange->Attribute("site");
						finalState = pStateChange->Attribute("finalState");
					}

					//First grab the component that is going to change...
					component *c;
					int finalStateInt = 0;
					if(!lookup(c, site, comps, symMap)) return false;
					// Check if this is modifying a population (illegal!)
					if ( c->t->getMoleculeType()->isPopulationType() )
					{
						cerr << "Attempt to change state of a population type molecule in ReactionClass: '"
						     << rxnName << "'. Quitting." << endl;
						return false;
					}

					++arrheniusStateChangeCount;
					arrheniusStateSiteId = site;
					arrheniusStateTo = finalState;
					arrheniusStateComponent = c->symPermutationName;
					arrheniusStateMoleculeType = c->t->getMoleculeType();
					findReactantComponentState(
							pListOfReactantPatterns, site, arrheniusStateFrom);

					//handle both increment and decrement states first...
					if(finalState=="PLUS") {
						if(!ts->addIncrementStateTransform(c->t,c->symPermutationName)) return false;

						if(verbose) {
							cout<<"\t\t\t***Identified increment state of site: "+c->t->getMoleculeTypeName()+"("+c->symPermutationName;
							cout<<") to new state value: oldStateValue+1"<<endl;
						}
					}
					else if(finalState=="MINUS") {
						if(!ts->addDecrementStateTransform(c->t,c->symPermutationName)) return false;

						if(verbose) {
							cout<<"\t\t\t***Identified decrement state of site: "+c->t->getMoleculeTypeName()+"("+c->symPermutationName;
							cout<<") to new state value: oldStateValue-1"<<endl;
						}

					}
					else {

						//Here, we handle your typical state change operation
						try {

							string lookupname = c->symPermutationName;
							if(allowedStates.find(c->t->getMoleculeTypeName()+"_"+lookupname+"_"+finalState)==allowedStates.end()) {

								//if(c->t->getMoleculeType()->isEquivalentComponent(c->name)) {
								//	lookupname = c->name;
								//}
								//if(allowedStates.find(c->t->getMoleculeTypeName()+"_"+lookupname+"_"+finalState)==allowedStates.end()) {
									cout<<"Error! in NFinput, when looking up state: "<<c->t->getMoleculeTypeName()+"_"+c->symPermutationName+"_"+finalState<<endl;
									cout<<"Could not find this in the list of allowed states!  exiting!"<<endl;
									throw std::runtime_error("NFsim XML input error at line 3501");
								//}
							}
							finalStateInt = allowedStates.find(c->t->getMoleculeTypeName()+"_"+lookupname+"_"+finalState)->second;
							//cout<<"found:"<<finalStateInt<<endl;
						} catch (exception& e) {
							cerr<<"Error in adding a state change operation in ReactionClass: '"+rxnName+"'."<<endl;
							cerr<<"It seems that the final state is not valid."<<endl;
							return false;
						}
						if(!ts->addStateChangeTransform(c->t,c->symPermutationName,finalStateInt)) return false;
						if(verbose) {
							cout<<"\t\t\t***Identified state change of site: "+c->t->getMoleculeTypeName()+"("+c->symPermutationName;
							cout<<") to new state value: " + finalState<<endl;
						}
					}
				}


				//Extract out removal of bonds (Must do this before creation of bonds!  Otherwise
				//it is possible to add a bond before another was deleted in the same rule!  This
				//would give you an error!)
				// Capture binding site names for Arrhenius rule expansion (eBNGL)
				string addBondSite1, addBondSite2;
				string addBondSite1Id, addBondSite2Id;
				MoleculeType *addBondType1 = NULL, *addBondType2 = NULL;
				string deleteBondSite1, deleteBondSite2;
				string deleteBondSite1Id, deleteBondSite2Id;
				MoleculeType *deleteBondType1 = NULL, *deleteBondType2 = NULL;
				bool deleteBondSeparatesProducts = false;
				bool deleteBondKeepsProductsConnected = false;
				int deleteBondCount = 0, addBondCount = 0;
				Element *pDeleteBond;
				for ( pDeleteBond = pListOfOperations->FirstChildElement("DeleteBond");
						pDeleteBond != 0;  pDeleteBond = pDeleteBond->NextSiblingElement("DeleteBond") )
				{
					//Make sure all the information about the unbinding operation change is here
					string site1,site2;
					if(!pDeleteBond->Attribute("site1") || !pDeleteBond->Attribute("site2")) {
						cerr<<"A specified binding operation in ReactionClass: '"+rxnName+"' does not "<<endl;
						cerr<<"have a valid site1 or site2 attribute.  Quitting."<<endl;
						return false;
					} else {
						site1 = pDeleteBond->Attribute("site1");
						site2 = pDeleteBond->Attribute("site2");
						// Reject operations on newly added molecule species (Product Patterns)
						if (site1.find("_PP") != string::npos || site2.find("_PP") != string::npos) {
							cerr << "A specified DeleteBond operation in ReactionClass: '" << rxnName << "' involves " << endl;
							cerr << "a newly added molecule species, which is invalid.  Quitting." << endl;
							return false;
						}
					}



					component *c1;
					component *c2;
					if(!lookup(c1, site1, comps, symMap)) return false;
					if(!lookup(c2, site2, comps, symMap)) return false;
					++deleteBondCount;
					deleteBondSite1 = c1->symPermutationName;
					deleteBondSite2 = c2->symPermutationName;
					deleteBondSite1Id = site1;
					deleteBondSite2Id = site2;
					deleteBondType1 = c1->t->getMoleculeType();
					deleteBondType2 = c2->t->getMoleculeType();

					//Even though we had to make sure both ends exist, and we really only need one transformation
					//we give both templates so we can check for symmetric unbinding
					// Arvind Rasi Subramaniam: Modified the method below to create
					// an extra empty transformation for the binding partner
					// for inferring connectivity later on.
					// Does the rule write "+" or "." between the two molecules this
					// bond joins? With "+" it may fire only if they really come apart,
					// with "." only if they do not.
					int productRelation = deleteBondProductRelation(pRxnRule, site1, site2);
					if (productRelation == PRODUCTS_UNKNOWN && ts->getNreactants() == 1 && numProductPatterns > 1) {
						// The rule's Map does not say where these molecules go. XML written
						// by old versions of BioNetGen gives its MapItems no targetID at all.
						// Fall back on the rule NFsim used before it read the Map: a rule with
						// one reactant pattern and several product patterns separates the two
						// molecules of every bond it deletes.
						productRelation = PRODUCTS_SEPARATE;
					}
					bool separatesProducts = (productRelation == PRODUCTS_SEPARATE);
					bool keepsProductsConnected = (productRelation == PRODUCTS_TOGETHER);
					deleteBondSeparatesProducts = separatesProducts;
					deleteBondKeepsProductsConnected = keepsProductsConnected;
					if(!ts->addUnbindingTransform(c1->t, c1->symPermutationName, c2->t, c2->symPermutationName, separatesProducts, keepsProductsConnected)) return false;
					if(verbose) {
						cout<<"\t\t\t***Identified unbinding of site: "+c1->t->getMoleculeTypeName()+"("+c1->symPermutationName + ")";
						cout<<" to site " + c2->t->getMoleculeTypeName()+"("+c2->symPermutationName<<")"<<endl;
						if(separatesProducts) cout<<"\t\t\t   (the two molecules must end up in different complexes)"<<endl;
						if(keepsProductsConnected) cout<<"\t\t\t   (the two molecules must stay in one complex)"<<endl;
					}

				}

				//Next extract out the new bonds that are formed
				Element *pAddBond;
				for ( pAddBond = pListOfOperations->FirstChildElement("AddBond");
						pAddBond != 0;  pAddBond = pAddBond->NextSiblingElement("AddBond") )
				{
					++addBondCount;
					string site1, site2;
					if( !pAddBond->Attribute("site1") || !pAddBond->Attribute("site2") )
					{
						cerr << "A specified binding operation in ReactionClass: '" << rxnName << "' does not\n"
						     << "have a valid site1 or site2 attribute.  Quitting." << endl;
						return false;
					}
					else
					{
						site1 = pAddBond->Attribute("site1");
						site2 = pAddBond->Attribute("site2");
					}

					// NFsim now is able to add bonds to newly created molecules. While processing
					//  AddMoleculeTransforms, we created components corresponding to new molecules
					//  and inserted maps from site id to component object into 'comps'
					// --Justin, 3Mar2011

					// Adding newly created molecules that are bound turns out to not be compatible with
					// generalized checks for null conditions because in TransformationSet::transform, the
					// null conditions are checked before new molecules are created.  You cannot create
					// new molecules before you check for null conditions, because otherwise if a null
					// condition is met, then the newly created molecules would have to be removed from
					// the system.  But if the new molecules are not created yet, then the check for null
					// conditions creates a segfault in some cases because it is looking into a mappingset
					// that has a null mapping.  Checking for null mappings is insuffecient, because mappings
					// are not required to be cleared after comparisons or usage, thus there can be dangling
					// mappings which will not match null, but still may be incorrect.  The work around implemented
					// here addresses this by creating a new type of transformation that is unique for binding
					// reactions taking place between newly created molecules.  For these binding reactions, a null
					// condition can never be met because molecularity constraints cannot be broken by a new molecule,
					// because that molecule did not exist before.  To check for bonds to new molecules, we use the
					// component lookup name, which if pointing to a reactant (designated in the XML by ..._RP_...),
					// then we know it existed, but if it is pointing to a product (designated by ..._PP_...), we
					// know that it was created by this rule.
					// --michael Aug2011

					component *c1;
					component *c2;

					if ( !lookup( c1, site1, comps, symMap) ) return false;
					if ( !lookup( c2, site2, comps, symMap) ) return false;


					// check if these are bonds to new product molecules
					string::size_type PPpos1 = site1.find("_PP"); string::size_type PPpos2 = site2.find("_PP");
					// if either is a new molecule, set the flag so that we use the special
					// newMoleculeBinding transform instead of the standard transform.
					bool isNewMoleculeBond = false;
					if(PPpos1!=string::npos || PPpos2!=string::npos) {
						isNewMoleculeBond = true;
					}


					// Check if this is binding a population (illegal!)
					if (    c1->t->getMoleculeType()->isPopulationType()
						 || c2->t->getMoleculeType()->isPopulationType() )
					{
						cerr << "Attempt to AddBond at site on a population type molecule in ReactionClass: '"
						     << rxnName << "'. Quitting." << endl;
						return false;
					}

					//Make sure we only block binding on the same complex if they were on separate reactants
					//if this is an internal binding, then we have to allow it, even if we have the flag
					//that blocks same complex binding...
					//cout<<"\n"<<site1<<endl;
					//cout<<site2<<endl;

					// Comment about binding to new product molecules
					// 1) Binding two new molecules:
					// 2) Binding a new molecule and an existing molecule:

					int underScore1 = site1.find_first_of("_");
					int underScore2 = site2.find_first_of("_");

					string reactantNum1 = site1.substr( 0, site1.find_first_of("_",underScore1+1) );
					string reactantNum2 = site2.substr( 0, site2.find_first_of("_",underScore2+1) );
					//cout << "reactant1: " << reactantNum1 << endl;
					//cout << "reactant2: " << reactantNum2 << endl;

					// Handling inter- and intra-complex binding is now part of a general procedure
					//  for handling reaction molecularity  --Justin, 4Mar2011

					// Add binding transform
					if(isNewMoleculeBond) {
						if ( !ts->addNewMoleculeBindingTransform( c1->t, c1->symPermutationName, c2->t, c2->symPermutationName) )
							return false;
					} else {
						if ( !ts->addBindingTransform( c1->t, c1->symPermutationName, c2->t, c2->symPermutationName) )
							return false;
						// Capture binding sites for Arrhenius rule expansion
						addBondSite1 = c1->symPermutationName;
						addBondSite2 = c2->symPermutationName;
						addBondSite1Id = site1;
						addBondSite2Id = site2;
						addBondType1 = c1->t->getMoleculeType();
						addBondType2 = c2->t->getMoleculeType();
					}

					if (verbose)
					{
						cout << "\t\t\t***Identified binding of site: " << c1->t->getMoleculeTypeName()
						     << "(" << c1->symPermutationName << ")" << " to site " << c2->t->getMoleculeTypeName()
						     << "(" << c2->symPermutationName << ")" << endl;
						if(isNewMoleculeBond)
							cout << "\t\t\t   (this bond connects a new molecule that was synthesized by this rule)" << endl;
					}
				}


				//Next extract out compartment changes or transport operations
				Element *pChangeCompartment;
				for ( pChangeCompartment = pListOfOperations->FirstChildElement("ChangeCompartment");
						pChangeCompartment != 0;  pChangeCompartment = pChangeCompartment->NextSiblingElement("ChangeCompartment") )
				{
					string id, destination;
					if( !pChangeCompartment->Attribute("id") || !pChangeCompartment->Attribute("destination") )
					{
						cerr << "A specified ChangeCompartment operation in ReactionClass: '" << rxnName << "' does not\n"
						     << "have a valid id or destination attribute.  Quitting." << endl;
						return false;
					}
					else
					{
						id = pChangeCompartment->Attribute("id");
						destination = pChangeCompartment->Attribute("destination");
					}

					bool moveConnected = false;
					if (pChangeCompartment->Attribute("moveConnected")) {
						string mcVal = pChangeCompartment->Attribute("moveConnected");
						moveConnected = (mcVal == "1" || mcVal == "true" || mcVal == "True");
					}

					const bool isSpeciesTransport = (reactantIndexMap.find(id) != reactantIndexMap.end());
					if (isSpeciesTransport) moveConnected = true;

					component *c;
					if ( !lookup(c, id, comps, symMap) ) return false;

					Compartment *comp = s->getCompartment(destination);
					if ( !comp ) {
						cerr << "A specified ChangeCompartment operation in ReactionClass: '" << rxnName << "' refers to\n"
						     << "unknown compartment: " << destination << ". Quitting." << endl;
						return false;
					}

					if ( !ts->addMoveTransform(c->t, comp, moveConnected, isSpeciesTransport) ) return false;
					s->setUsingComplex(true);

					if (verbose)
					{
						cout << "\t\t\t***Identified compartment change of molecule: " << c->t->getMoleculeTypeName()
						     << " to compartment: " << destination;
						if (moveConnected) cout << " (with MoveConnected)";
						cout << endl;
					}
				}


				//Next extract out anything that is destroyed
				Element *pDelete;
				for ( pDelete = pListOfOperations->FirstChildElement("Delete");
						pDelete != 0;  pDelete = pDelete->NextSiblingElement("Delete") )
				{
					//Make sure all the information about the state change is here
					string id,delMolKeyword;
					if(!pDelete->Attribute("id") || !pDelete->Attribute("DeleteMolecules")) {
						cerr<<"A specified delete operation in ReactionClass: '"+rxnName+"' does not "<<endl;
						cerr<<"have a valid id attribute or a DeleteMolecules attribute.  Quitting."<<endl;
						return false;
					} else {
						try {
							id = pDelete->Attribute("id");
							delMolKeyword = pDelete->Attribute("DeleteMolecules");


							//Here we can check if we are referencing a Molecule for deletion (As opposed to
							//the entire complex)
							int M_position = id.find_first_of("M");
							if(M_position>=0) {
								if(verbose) {
									cout<<"\t\t\t***Identified deletion of a molecule: "+id<<". ";
									if(delMolKeyword.compare("0")==0) {
										cout<<"\n\t\t\t\tDeleteMolecules keyword is turned off."<<endl;
									} else {
										cout<<"\n\t\t\t\tDeleteMolecules keyword is turned on, so only this specific molecule will be removed."<<endl;
									}
								}


								//Pointing to just a single molecule, so retrieve that molecule
								//cout<<"pointing to just a single molecule, so retrieve it."<<endl;
								component c = comps.find(id)->second;

								if(delMolKeyword.compare("0")==0) {
									//Pointing to a single molecule, no DeleteMolecules keyword, so delete it conditional
									cout<<"No delete molecule keyword, so delete this molecule, conditional on"
											"the fact that it cannot create multiple additional species."<<endl;

									//Give a warning, because the behavior of this function is very strange indeed!!!
									cerr<<"\nERROR!  You created a reaction ("+rxnName+") that deletes a molecule, but you did not use"<<endl;
									cerr<<"the 'DeleteMolecules' keyword.  Thus, conforming with BNGL specification, this rule will not"<<endl;
									cerr<<"delete the molecule IF the deletion creates two disjoint species that are no longer connected."<<endl;
									cerr<<"NFsim doesn't believe in this weird behavior, so NFsim enforces the use of the DeleteMolecules "<<endl;
									cerr<<"keyword in such situations, as in this rule.  So go update your rule now.\n"<<endl;
									return false;

									if ( c.mt->isPopulationType() )
									{
										if(!ts->addDeleteMolecule(c.t,TransformationFactory::DECREMENT_POPULATION)) return false;
									}
									else
									{
										if(!ts->addDeleteMolecule(c.t,TransformationFactory::DELETE_MOLECULES_NO_KEYWORD)) return false;
									}
								} else {
									//Pointing to a single molecule, DeleteMolecules keyword is on, so delete it regardless
									//cout<<"Using the DeleteMolecules keyword, so delete only the molecules"
									//	" that are being pointed to..."<<endl;
									if ( c.t->getMoleculeType()->isPopulationType() )
									{
										if(!ts->addDecrementPopulation(c.t)) return false;
									}
									else
									{
										if(!ts->addDeleteMolecule(c.t,TransformationFactory::DELETE_MOLECULES)) return false;
										// What the rule says about the molecules this one was holding.
										if(!recordSurvivorsOfDeletedMolecule(pRxnRule, id, ts, comps)) return false;
									}
								}
							}

							else if(comps.find(id)!=comps.end()) {
								if(verbose) {
									cout<<"\t\t\t***Identified deletion of the complete pattern: "+id<<". ";
									if(delMolKeyword.compare("0")==0) {
										cout<<"\n\t\t\t\tDeleteMolecules keyword is turned off, so the full species will be removed."<<endl;
									} else {
										cout<<"\n\t\t\t\tDeleteMolecules keyword is turned on, so only the molecules in the pattern will be removed."<<endl;
									}
								}

								// get component
								component c = comps.find(id)->second;
								if(delMolKeyword.compare("0")==0) {
									//Pointing to the whole complex, no DeleteMolecules keyword, so delete it all!
									//cout<<"Pointing to the whole complex, without DeleteMolecules keyword, so delete it and all connected..."<<endl;
									component c = comps.find(id)->second;
									if ( c.t->getMoleculeType()->isPopulationType() )
									{   // we're dealing with a population here, create a decrement population transform
										if(!ts->addDecrementPopulation(c.t)) return false;
									}
									else
									{	// we're dealing with a particle here, create regular delete transform
										if(!ts->addDeleteMolecule(c.t,TransformationFactory::COMPLETE_SPECIES_REMOVAL)) return false;
									}
								}
								else
								{
									//Pointing to the whole complex, DeleteMolecules keyword is turned on.  According to
									//BNGL logic, this will only delete the molecule(s) specified in the pattern, and not
									//the entire species.  Fortunately, BNG should detect that the keyword is on, and pass
									//deletion of individual molecules, not of the entire species.  so if we get here, then
									//there was an error in BNG!!

									cerr<<"\nERROR!  You created a reaction ("+rxnName+") that deletes a molecule, and you did use"<<endl;
									cerr<<"the 'DeleteMolecules' keyword.  Unfortunately, BNG provided NFsim with information about"<<endl;
									cerr<<"deleting an entire species.  This error should never happen, but if it does, contact us"<<endl;
									cerr<<"through the NFsim or BioNetGen websites to report this error.  "<<endl;

									return false;
								}




							} else {
								cerr<<"Error in adding an delete molecule operation in ReactionClass: '"+rxnName+"'."<<endl;

								cerr<<"Invalid read!  Looking for "<<id<<" but could not find it!"<<endl;
								throw std::runtime_error("NFsim XML input error at line 3870");
							}
							//cout<<"Templates.size() "<<templates.size()<<endl;
							//c.t->printDetails();

						} catch (exception& e) {
							cerr<<"Error in adding an delete molecule operation in ReactionClass: '"+rxnName+"'."<<endl;
							cerr<<"It seems that I couldn't find the molecule to delete that you are refering to. (I was looking for ID: "<<pDelete->Attribute("id")<<endl;
							return false;
						}
					}

				}


				// For a rule with several product patterns, place its molecules in
				// them, for the product-side checks.
				if (!placeProductPatterns(pRxnRule, reactants, ts)) return false;

				// Parse ListOfExcludeProducts and ListOfIncludeProducts now that
				// all operations and reactant mappings are registered, anchoring
				// each filter to the product pattern named by its id (either a
				// ProductPattern/@id such as "RR1_PP1" or a 1-based index).
				if (pRxnRule->FirstChildElement("ListOfExcludeProducts") != 0 ||
				    pRxnRule->FirstChildElement("ListOfIncludeProducts") != 0)
				{
					vector<Element *> productPatternElems;
					map<string, int> productIndexMap;
					Element *pLPP = pRxnRule->FirstChildElement("ListOfProductPatterns");
					if (pLPP != 0) {
						for (Element *pp = pLPP->FirstChildElement("ProductPattern");
						     pp != 0; pp = pp->NextSiblingElement("ProductPattern")) {
							int idx = (int)productPatternElems.size();
							productPatternElems.push_back(pp);
							if (pp->Attribute("id")) {
								productIndexMap[pp->Attribute("id")] = idx;
							}
						}
					}
					map<string, string> targetToSourceMol;
					Element *pMapElem = pRxnRule->FirstChildElement("Map");
					if (pMapElem != 0) {
						for (Element *pItem = pMapElem->FirstChildElement("MapItem");
						     pItem != 0; pItem = pItem->NextSiblingElement("MapItem")) {
							const char *src = pItem->Attribute("sourceID");
							const char *dst = pItem->Attribute("targetID");
							if (src && dst) targetToSourceMol[dst] = src;
						}
					}

					auto resolveProductIndex = [&](const string &productId, const char *tagName, int &outIdx) -> bool {
						auto it = productIndexMap.find(productId);
						if (it != productIndexMap.end()) {
							outIdx = it->second;
							return true;
						}
						try {
							size_t pos = 0;
							int oneBased = stoi(productId, &pos);
							if (pos == productId.size() && oneBased >= 1 &&
							    (size_t)(oneBased - 1) < productPatternElems.size()) {
								outIdx = oneBased - 1;
								return true;
							}
						} catch (...) {}
						cerr << "Error:: " << tagName << " id '" << productId
						     << "' is not a valid product pattern in reaction " << rxnName << endl;
						return false;
					};

					auto findProductAnchor = [&](int productIndex,
					                             bool &anchorIsAdded, int &anchorAddIndex,
					                             TemplateMolecule *&anchorTemplate) {
						anchorIsAdded = false;
						anchorAddIndex = -1;
						anchorTemplate = 0;
						if (productIndex < 0 || (size_t)productIndex >= productPatternElems.size()) return;
						Element *pp = productPatternElems[(size_t)productIndex];
						Element *pMols = pp ? pp->FirstChildElement("ListOfMolecules") : 0;
						TemplateMolecule *fallbackTemplate = 0;
						for (Element *pm = pMols ? pMols->FirstChildElement("Molecule") : 0;
						     pm != 0; pm = pm->NextSiblingElement("Molecule")) {
							const char *molId = pm->Attribute("id");
							if (!molId) continue;
							auto mit = targetToSourceMol.find(molId);
							if (mit != targetToSourceMol.end()) {
								auto rit = reactants.find(mit->second);
								if (rit != reactants.end() && rit->second != 0) {
									if (rit->second->getN_mapGenerators() > 0) {
										anchorTemplate = rit->second;
										return;
									}
									if (fallbackTemplate == 0) fallbackTemplate = rit->second;
								}
							}
						}
						if (fallbackTemplate != 0) {
							anchorTemplate = fallbackTemplate;
							return;
						}
						// Otherwise look for a newly created molecule in this product pattern.
						for (unsigned int ai = 0; ai < addedProductPatterns.size(); ++ai) {
							if (pp->Attribute("id") && addedProductPatterns[ai] == pp->Attribute("id")) {
								anchorIsAdded = true;
								anchorAddIndex = (int)ai;
								return;
							}
						}
						if (pMols != 0) {
							for (Element *pm = pMols->FirstChildElement("Molecule");
							     pm != 0; pm = pm->NextSiblingElement("Molecule")) {
								const char *molId = pm->Attribute("id");
								if (!molId) continue;
								for (unsigned int ai = 0; ai < addedProductPatterns.size(); ++ai) {
									if (addedProductPatterns[ai] == molId) {
										anchorIsAdded = true;
										anchorAddIndex = (int)ai;
										return;
									}
								}
							}
						}
					};

					const char *prodFilterTags[2] = { "ListOfExcludeProducts", "ListOfIncludeProducts" };
					int nextClauseId = 1;
					for (int tagIdx = 0; tagIdx < 2; ++tagIdx) {
						const bool isExclude = (tagIdx == 0);
						const char *tagName = prodFilterTags[tagIdx];
						for (Element *pFilter = pRxnRule->FirstChildElement(tagName);
						     pFilter != 0; pFilter = pFilter->NextSiblingElement(tagName))
						{
							if (!pFilter->Attribute("id")) {
								cerr << "Error:: " << tagName << " in " << rxnName << " has no id attribute!" << endl;
								return false;
							}
							int productIndex = -1;
							if (!resolveProductIndex(pFilter->Attribute("id"), tagName, productIndex)) {
								return false;
							}
							bool anchorIsAdded = false;
							int anchorAddIndex = -1;
							TemplateMolecule *anchorTemplate = 0;
							findProductAnchor(productIndex, anchorIsAdded, anchorAddIndex, anchorTemplate);
							int clauseId = nextClauseId++;

							for (Element *pPat = pFilter->FirstChildElement("Pattern");
							     pPat != 0; pPat = pPat->NextSiblingElement("Pattern")) {
								string patternId = pPat->Attribute("id") ? pPat->Attribute("id") : "";
								Element *pListOfMols = pPat->FirstChildElement("ListOfMolecules");
								if (pListOfMols) {
									map<string, component> dummyComps, dummySymMap;
									map<string, TemplateMolecule*> dummyTemplates;
									Compartment *filterPatternCompartment = NULL;
									if (!resolvePatternDefaultCompartment(pPat, s, patternId, "Pattern", filterPatternCompartment)) return false;
									TemplateMolecule *tm = readPatternT(pListOfMols, s, parameter, allowedStates, patternId, dummyTemplates, dummyComps, dummySymMap, verbose, suggestedTraversalLimit, filterPatternCompartment);
									if (tm != NULL) {
										if (isExclude) {
											ts->addExcludeProduct(productIndex, tm, dummyTemplates,
											                      anchorTemplate, anchorIsAdded ? anchorAddIndex : -1);
										} else {
											ts->addIncludeProduct(productIndex, tm, dummyTemplates,
											                      anchorTemplate, anchorIsAdded ? anchorAddIndex : -1, clauseId);
										}
									} else {
										cerr << "Error reading pattern for " << tagName << " in reaction " << rxnName << endl;
										return false;
									}
								}
							}
						}
					}
				}


				///////////////////////////////////////////////////////////////////////////////////////////////////////////////////
				// With the transforations now set, Let's actually create the reaction (remember to finalize the TransformationSet!
				//We can't finalize the transformation set here anymore! we have to do it just before we create
				//the reaction because we still have to add function pointers!!
				//ts->finalize();
				ReactionClass *r = 0;
				bool totalRateFlag=false;

				double volumeConversion = 1.0;
				Compartment *zeroOrderProductComp = NULL;
				if (ts->getNreactants() == 0) {
					// Determine the species compartment of each ProductPattern,
					// matching BioNetGen's Rxn.pm zero-order unit conversion
					// (RuleWorld/nfsim#185): if all products share one compartment,
					// scale by its size alone (without NumberPerQuantityUnit); if
					// products span multiple compartments, warn and apply no factor.
					vector<Compartment *> productPatternComps;
					if (pListOfProductPatterns) {
						for (auto *pProd = pListOfProductPatterns->FirstChildElement("ProductPattern");
								pProd != 0; pProd = pProd->NextSiblingElement("ProductPattern")) {
							auto *pListOfMols = pProd->FirstChildElement("ListOfMolecules");
							if (!pListOfMols) continue;
							bool hasRealMolecule = false;
							Compartment *patternSpComp = NULL;
							if (pProd->Attribute("compartment")) {
								patternSpComp = s->getCompartment(pProd->Attribute("compartment"));
							}
							for (auto *pMol = pListOfMols->FirstChildElement("Molecule");
									pMol != 0; pMol = pMol->NextSiblingElement("Molecule")) {
								string mName = pMol->Attribute("name") ? pMol->Attribute("name") : "";
								if (mName == "Null" || mName == "NULL" || mName == "null" ||
										mName == "Trash" || mName == "TRASH" || mName == "trash") {
									continue;
								}
								hasRealMolecule = true;
								if (pMol->Attribute("compartment")) {
									Compartment *mc = s->getCompartment(pMol->Attribute("compartment"));
									if (mc != NULL && (patternSpComp == NULL ||
											mc->getSpatialDimensions() < patternSpComp->getSpatialDimensions())) {
										patternSpComp = mc;
									}
								}
							}
							if (hasRealMolecule && patternSpComp != NULL) {
								productPatternComps.push_back(patternSpComp);
							}
						}
					}
					if (!productPatternComps.empty()) {
						bool allSame = true;
						for (size_t i = 1; i < productPatternComps.size(); ++i) {
							if (productPatternComps[i] != productPatternComps[0]) {
								allSame = false;
								break;
							}
						}
						if (allSame) {
							zeroOrderProductComp = productPatternComps[0];
							volumeConversion = zeroOrderProductComp->getSize();
						} else {
							cerr << "Warning: ReactionRule '" << rxnName
							     << "' synthesizes products in multiple compartments; "
							     << "applying no volume scaling factor (matching BioNetGen)." << endl;
						}
					}
				}

				///////////////////////////////////////////////////////////////////////////////////////////////////////////////////
				//  Read in the rate law for this reaction
				Element *pRateLaw = pRxnRule->FirstChildElement("RateLaw");
				if(!pRateLaw){
					cerr<<"!!Error:: ReactionRule "<<rxnName<<" contains no rate law specification!"<<endl;
					return false;
				}

				if( !pRateLaw->Attribute("totalrate") ) {
					cerr<<"\n!!Error! This XML file was generated using an older version of BioNetGen that does not support the 'TotalRate' convention!"<<endl;
					cerr<<"You should upgrade your BioNetGen distribution now, or download the latest NFsim package, and regenerate this XML file."<<endl;
				} else {
					try {
						int rf = NFutil::convertToInt(pRateLaw->Attribute("totalrate"));
						if(rf>0) totalRateFlag=true;
						if(verbose) cout<<"\t\t\tTotal rate flag = "<<totalRateFlag<<endl;
					} catch (std::runtime_error &e1) {
						//cerr<<e1.what()<<endl;
						cerr<<"Error!! totalrate flag for ReactionRule "<<rxnName<<" was not set properly.  quitting."<<endl;
						throw std::runtime_error("NFsim XML input error at line 3941");
					}
				}

				if(!pRateLaw->Attribute("id") || !pRateLaw->Attribute("type")) {
					cerr<<"!!Error:: ReactionRule "<<rxnName<<" rate law specification: cannot read 'id' or 'type' attribute!"<<endl;
						return false;
				}
				else {
					string rateLawName = pRateLaw->Attribute("id");
					string rateLawType = pRateLaw->Attribute("type");

					if(verbose) cout<<"\t\t\tRate Law for Reaction is: "<<rateLawType<<endl;

					if (totalRateFlag && (rateLawType == "Arrhenius" || rateLawType == "MM")) {
						cerr << "Error!! TotalRate keyword is not compatible with "
						     << rateLawType << " type RateLaw for ReactionRule "
						     << rxnName << "." << endl;
						delete ts;
						return false;
					}

					if(rateLawType=="Arrhenius")
					{
						/* Signed reservoir work from driven_by(). Absent means
						 * W = 0, which reproduces the undriven rates exactly.
						 * An unreadable or non-finite value fails closed rather
						 * than defaulting to zero, because a silently dropped
						 * drive changes the model's cycle affinity. */
						double rule_drivingWork = 0.0;
						string rule_drivingWorkExpr;
						if (pRateLaw->Attribute("drivingWork")) {
							if (!bng::compile::energy::generalEnergyEnabled()) {
								cerr << "Error!! ReactionRule " << rxnName
								     << " carries drivingWork but "
								     << bng::compile::energy::generalEnergyGateName()
								     << " is not set. Quitting." << endl;
								return false;
							}
							const string workText = pRateLaw->Attribute("drivingWork");
							rule_drivingWorkExpr = workText;
							try {
								rule_drivingWork = NFinput::evaluateEnergyExpression(workText, parameter);
							} catch (...) {
								cerr << "Error!! cannot resolve drivingWork '"
								     << workText << "' for ReactionRule "
								     << rxnName << ". Quitting." << endl;
								return false;
							}
							if (!std::isfinite(rule_drivingWork)) {
								cerr << "Error!! drivingWork for ReactionRule " << rxnName
								     << " is not finite. Quitting." << endl;
								return false;
							}
						}

						bool includeArrheniusReverse = true;
						if (pRxnRule->Attribute("energyIncludeReverse")) {
							try {
								includeArrheniusReverse =
										NFutil::convertToInt(
												pRxnRule->Attribute("energyIncludeReverse")) != 0;
							} catch (std::runtime_error &e1) {
								cerr << "Error!! energyIncludeReverse for ReactionRule "
								     << rxnName << " was not set properly. Quitting." << endl;
								return false;
							}
						}
						// Energy-based rule: expand into multiple BasicRxnClass instances
						// using the Sekar rule expansion algorithm.
						//
						ts->finalize();

						// Read the activation energy (Ea0) from the rate constant
						Element *pListOfRateConstants = pRateLaw->FirstChildElement("ListOfRateConstants");
						if(!pListOfRateConstants) {
							cerr << "Arrhenius rule " << rxnName << " has no ListOfRateConstants!" << endl;
							return false;
						}
						Element *pRateConstant = pListOfRateConstants->FirstChildElement("RateConstant");
						if(!pRateConstant) {
							cerr << "Arrhenius rule " << rxnName << " has no valid RateConstant!" << endl;
							return false;
						}
						// BNG2 Arrhenius format: [0]=phi (prefactor), [1]=Ea0 (activation energy)
						string phi_v_str = pRateConstant->Attribute("value");
						double rule_phi = 1.0;
						try { rule_phi = NFinput::evaluateEnergyExpression(phi_v_str, parameter); }
						catch (...) {
							cerr << "Cannot resolve phi parameter '" << phi_v_str
							     << "' for Arrhenius rule " << rxnName << endl;
							return false;
						}
						if (!std::isfinite(rule_phi)) {
							cerr << "Error!! phi parameter for Arrhenius rule " << rxnName
							     << " is not finite. Quitting." << endl;
							return false;
						}

						Element *pRateConstant2 = pRateConstant->NextSiblingElement("RateConstant");
						if (!pRateConstant2 || !pRateConstant2->Attribute("value")) {
							cerr << "Arrhenius rule " << rxnName << " missing second (Ea0) RateConstant!" << endl;
							return false;
						}
						string rateValue = pRateConstant2->Attribute("value");
						double Ea0 = 0;
						try { Ea0 = NFinput::evaluateEnergyExpression(rateValue, parameter); }
						catch (...) {
							cerr << "Cannot resolve Ea0 parameter '" << rateValue
							     << "' for Arrhenius rule " << rxnName << endl;
							return false;
						}
						if (!std::isfinite(Ea0)) {
							cerr << "Error!! Ea0 parameter for Arrhenius rule " << rxnName
							     << " is not finite. Quitting." << endl;
							return false;
						}

						Element *operation = pListOfOperations->FirstChildElement();
						if (!operation || operation->NextSiblingElement()) {
							cerr << "Arrhenius rule " << rxnName
							     << " must have one reaction-center operation." << endl;
							delete ts;
							return false;
						}
						const bool bng3EnergyRule = pRxnRule->Attribute("energyIncludeReverse");
						const bool includeReverse = bng3EnergyRule && includeArrheniusReverse;
						const std::size_t firstNewReaction = s->getAllReactionsRef().size();
						ArrheniusRuleContext xmlRuleCtx;
						xmlRuleCtx.phiExpr = [s, phi_v_str]() -> double {
							map<string, double> params = s->getParameterMap();
							return NFinput::evaluateEnergyExpression(phi_v_str, params);
						};
						xmlRuleCtx.ea0Expr = [s, rateValue]() -> double {
							map<string, double> params = s->getParameterMap();
							return NFinput::evaluateEnergyExpression(rateValue, params);
						};
						if (!rule_drivingWorkExpr.empty()) {
							xmlRuleCtx.drivingWorkExpr = [s, rule_drivingWorkExpr]() -> double {
								map<string, double> params = s->getParameterMap();
								return NFinput::evaluateEnergyExpression(rule_drivingWorkExpr, params);
							};
						}
						if (reactantCompartments.size() >= 1) xmlRuleCtx.reactantCompartments[0] = reactantCompartments[0];
						if (reactantCompartments.size() >= 2) xmlRuleCtx.reactantCompartments[1] = reactantCompartments[1];
						if (addBondCount == 1 && ts->getNreactants() == 2 && s->getNumCompartments() > 0) {
							const bool hasWildcardComp =
								reactantCompartments.size() != 2 ||
								reactantCompartments[0] == NULL || reactantCompartments[1] == NULL;
							if (hasWildcardComp) {
								double uSize = 0.0; int uDim = 0;
								if (s->hasPlacementIndependentCompartmentSizes(uSize, uDim)) {
									xmlRuleCtx.volumeCompartments.push_back(s->getCompartments().begin()->second);
								} else {
									cerr << "Arrhenius rule " << rxnName
									     << " has wildcard reactant compartment on non-uniform compartment sizes, which is unsupported." << endl;
									delete ts;
									return false;
								}
							} else {
								if (reactantCompartments[0]->getSpatialDimensions() == 2 &&
								    reactantCompartments[1]->getSpatialDimensions() != 2) {
									xmlRuleCtx.volumeCompartments.push_back(reactantCompartments[1]);
								} else if (reactantCompartments[1]->getSpatialDimensions() == 2 &&
								           reactantCompartments[0]->getSpatialDimensions() != 2) {
									xmlRuleCtx.volumeCompartments.push_back(reactantCompartments[0]);
								} else {
									xmlRuleCtx.volumeCompartments.push_back(reactantCompartments[1]);
								}
							}
						}

						auto baseEnergyCompName = [](MoleculeType *mt, const string &compName) -> string {
							if (!mt || compName.empty()) return compName;
							try {
								int cIdx = mt->getCompIndexFromName(compName);
								if (mt->isEquivalentComponent(cIdx)) {
									return mt->getEquivalenceClassComponentNameFromComponentIndex(cIdx);
								}
							} catch (...) {}
							return compName;
						};

						// Preserve rule-level reactant context (states, free sites, !+ wildcards,
						// compartments, and 1-hop spectator bonds) across Arrhenius expansion,
						// failing closed on unsupported multi-hop/cyclic spectator topologies.
						auto populateXmlArrheniusContext = [&](
								const std::set<string> &centerCompIds,
								const std::map<string, int> &centerCompIdToSlot,
								const std::map<int, string> &centerRuntimeBySlot) -> bool {
							Element *pRPs = pRxnRule->FirstChildElement("ListOfReactantPatterns");
							if (!pRPs) return true;

							// bngsim: whether the model can ever bind a site, built on
							// first use (see sitesThatCanBind()); a model element that
							// cannot be found counts every site as one that can bind.
							std::set<std::pair<string, string> > canBindSites;
							bool canBindKnown = false, modelFound = false;
							auto siteCanBind = [&](const string &molName, const string &compName) {
								if (!canBindKnown) {
									if constexpr (std::is_same_v<Element, TiXmlElement>) {
										TiXmlNode *list = pRxnRule->Parent();
										TiXmlNode *model = list ? list->Parent() : nullptr;
										TiXmlElement *pModelEl = model ? model->ToElement() : nullptr;
										modelFound = pModelEl != nullptr;
										if (modelFound) canBindSites = NFinput::sitesThatCanBind(pModelEl);
									}
									canBindKnown = true;
								}
								return !modelFound || canBindSites.count(make_pair(molName, compName)) != 0;
							};

							struct XmlCompRec {
								string id;
								string name;
								string state;
								string numBonds;
							};
							struct XmlMolRec {
								string id;
								string name;
								string compartment;
								int rpIdx;
								vector<XmlCompRec> comps;
							};

							vector<XmlMolRec> allMols;
							map<string, int> molIdToIdx;
							map<string, pair<int, int> > compIdToMolComp;
							vector<pair<pair<int, int>, pair<int, int> > > allBonds;

							int rpIdx = 0;
							for (Element *pRP = pRPs->FirstChildElement("ReactantPattern");
									pRP != 0; pRP = pRP->NextSiblingElement("ReactantPattern"), ++rpIdx) {
								string rpComp = pRP->Attribute("compartment") ? pRP->Attribute("compartment") : "";
								Element *pMols = pRP->FirstChildElement("ListOfMolecules");
								if (pMols) {
									for (Element *pMol = pMols->FirstChildElement("Molecule");
											pMol != 0; pMol = pMol->NextSiblingElement("Molecule")) {
										XmlMolRec mr;
										mr.id = pMol->Attribute("id") ? pMol->Attribute("id") : "";
										mr.name = pMol->Attribute("name") ? pMol->Attribute("name") : "";
										mr.compartment = pMol->Attribute("compartment")
											? pMol->Attribute("compartment") : rpComp;
										mr.rpIdx = rpIdx;
										int mIdx = static_cast<int>(allMols.size());
										molIdToIdx[mr.id] = mIdx;
										Element *pComps = pMol->FirstChildElement("ListOfComponents");
										if (pComps) {
											for (Element *pComp = pComps->FirstChildElement("Component");
													pComp != 0; pComp = pComp->NextSiblingElement("Component")) {
												XmlCompRec cr;
												cr.id = pComp->Attribute("id") ? pComp->Attribute("id") : "";
												cr.name = pComp->Attribute("name") ? pComp->Attribute("name") : "";
												cr.state = pComp->Attribute("state") ? pComp->Attribute("state") : "";
												cr.numBonds = pComp->Attribute("numberOfBonds") ? pComp->Attribute("numberOfBonds") : "?";
												int cIdx = static_cast<int>(mr.comps.size());
												compIdToMolComp[cr.id] = make_pair(mIdx, cIdx);
												mr.comps.push_back(cr);
											}
										}
										allMols.push_back(mr);
									}
								}
								Element *pBonds = pRP->FirstChildElement("ListOfBonds");
								if (pBonds) {
									for (Element *pBond = pBonds->FirstChildElement("Bond");
											pBond != 0; pBond = pBond->NextSiblingElement("Bond")) {
										string s1 = pBond->Attribute("site1") ? pBond->Attribute("site1") : "";
										string s2 = pBond->Attribute("site2") ? pBond->Attribute("site2") : "";
										if (compIdToMolComp.count(s1) && compIdToMolComp.count(s2)) {
											allBonds.push_back(make_pair(compIdToMolComp[s1], compIdToMolComp[s2]));
										}
									}
								}
							}

							map<int, int> molIdxToSlot;
							for (const auto &kv : centerCompIdToSlot) {
								auto it = compIdToMolComp.find(kv.first);
								if (it == compIdToMolComp.end()) return false;
								molIdxToSlot[it->second.first] = kv.second;
							}

							map<pair<int, int>, pair<int, int> > bondPartnerBySite;
							vector<int> spectatorDegree(allMols.size(), 0);
							for (const auto &b : allBonds) {
								const int m1 = b.first.first, c1 = b.first.second;
								const int m2 = b.second.first, c2 = b.second.second;
								const string &id1 = allMols[m1].comps[c1].id;
								const string &id2 = allMols[m2].comps[c2].id;
								const bool isCenterBond = (centerCompIds.count(id1) && centerCompIds.count(id2));
								if (isCenterBond) continue;
								const bool in1 = (molIdxToSlot.count(m1) != 0);
								const bool in2 = (molIdxToSlot.count(m2) != 0);
								if ((in1 && in2) || (!in1 && !in2)) {
									cerr << "Arrhenius rule " << rxnName
									     << " has cyclic or multi-hop reactant context unsupported by expansion." << endl;
									return false;
								}
								bondPartnerBySite[make_pair(m1, c1)] = make_pair(m2, c2);
								bondPartnerBySite[make_pair(m2, c2)] = make_pair(m1, c1);
								if (!in1) spectatorDegree[m1]++;
								if (!in2) spectatorDegree[m2]++;
							}

							for (int mIdx = 0; mIdx < static_cast<int>(allMols.size()); ++mIdx) {
								if (molIdxToSlot.count(mIdx) != 0) continue;
								if (spectatorDegree[mIdx] != 1) {
									cerr << "Arrhenius rule " << rxnName
									     << " has disconnected or cyclic spectator molecule unsupported by expansion." << endl;
									return false;
								}
								for (int cIdx = 0; cIdx < static_cast<int>(allMols[mIdx].comps.size()); ++cIdx) {
									const auto &cr = allMols[mIdx].comps[cIdx];
									if (bondPartnerBySite.count(make_pair(mIdx, cIdx)) != 0) continue;
									if (cr.numBonds == "+" || (cr.numBonds == "0" && cr.state.empty())) {
										cerr << "Arrhenius rule " << rxnName
										     << " has bond/unbound constraint on spectator molecule unsupported by expansion." << endl;
										return false;
									}
									// bngsim: C(a!1,y~P) asks for y in state P and free;
									// a spectator's sites reach the expanded rule only as
									// partner states, which drop "free".  At a site nothing
									// can bind, "free" always holds and there is nothing to drop.
									if (cr.numBonds == "0" && siteCanBind(allMols[mIdx].name, cr.name)) {
										cerr << "Arrhenius rule " << rxnName
										     << " writes site " << allMols[mIdx].name << "." << cr.name
										     << " of a spectator molecule with a state and unbound; the"
										     << " expansion can keep the state but not the unbound"
										     << " requirement (write " << cr.name << "~" << cr.state
										     << "!? if a bond there does not matter)." << endl;
										return false;
									}
								}
							}

							for (const auto &kv : molIdxToSlot) {
								const int mIdx = kv.first;
								const int slotIdx = kv.second;
								const XmlMolRec &mr = allMols[mIdx];
								MoleculeType *mt = s->getMoleculeTypeByName(mr.name);
								if (!mt) return false;

								if (!mr.compartment.empty()) {
									Compartment *comp = s->getCompartment(mr.compartment);
									if (!comp) return false;
									xmlRuleCtx.reactantCompartments[slotIdx] = comp;
								}

								std::set<string> usedRuntimeSites;
								auto crtIt = centerRuntimeBySlot.find(slotIdx);
								if (crtIt != centerRuntimeBySlot.end() && !crtIt->second.empty()) {
									usedRuntimeSites.insert(crtIt->second);
								}

								for (int cIdx = 0; cIdx < static_cast<int>(mr.comps.size()); ++cIdx) {
									const XmlCompRec &cr = mr.comps[cIdx];
									const bool isCenter = (centerCompIds.count(cr.id) != 0);
									const bool requireEmpty = (cr.numBonds == "0");
									const bool requireBound = (cr.numBonds == "+");
									const bool hasState = !cr.state.empty() && cr.state != "?" && cr.state != "*";

									if (isCenter) {
										if (arrheniusStateChangeCount == 1) {
											auto bpIt = bondPartnerBySite.find(make_pair(mIdx, cIdx));
											if (bpIt != bondPartnerBySite.end()) {
												const XmlMolRec &pMol = allMols[bpIt->second.first];
												const XmlCompRec &pComp = pMol.comps[bpIt->second.second];
												ArrheniusRuleSiteConstraint sc;
												sc.reactantIdx = slotIdx;
												sc.compName = (crtIt != centerRuntimeBySlot.end() && !crtIt->second.empty())
													? crtIt->second : cr.name;
												sc.partnerType = pMol.name;
												sc.partnerComp = pComp.name;
												sc.partnerCompartment = pMol.compartment;
												for (const auto &pc : pMol.comps) {
													if (!pc.state.empty() && pc.state != "?" && pc.state != "*") {
														sc.partnerStates.emplace_back(pc.name, pc.state);
													}
												}
												xmlRuleCtx.siteConstraints.push_back(std::move(sc));
											} else if (requireEmpty || requireBound) {
												ArrheniusRuleSiteConstraint sc;
												sc.reactantIdx = slotIdx;
												sc.compName = (crtIt != centerRuntimeBySlot.end() && !crtIt->second.empty())
													? crtIt->second : cr.name;
												sc.requireEmpty = requireEmpty;
												sc.requireBound = requireBound;
												xmlRuleCtx.siteConstraints.push_back(std::move(sc));
											}
										} else if (hasState) {
											ArrheniusRuleSiteConstraint sc;
											sc.reactantIdx = slotIdx;
											sc.compName = (crtIt != centerRuntimeBySlot.end() && !crtIt->second.empty())
												? crtIt->second : cr.name;
											sc.stateName = cr.state;
											xmlRuleCtx.siteConstraints.push_back(std::move(sc));
										}
										continue;
									}

									auto bpIt = bondPartnerBySite.find(make_pair(mIdx, cIdx));
									const bool hasExplicitBond = (bpIt != bondPartnerBySite.end());
									if (!hasState && !requireEmpty && !requireBound && !hasExplicitBond)
										continue;

									string runtimeName = cr.name;
									if (mt->isEquivalentComponent(cr.name)) {
										auto smIt = symMap.find(cr.id);
										if (smIt != symMap.end() && !smIt->second.symPermutationName.empty()) {
											runtimeName = smIt->second.symPermutationName;
										} else {
											vector<string> candidates;
											for (int ci = 0; ci < mt->getNumOfComponents(); ++ci) {
												if (!mt->isEquivalentComponent(ci)) continue;
												if (mt->getEquivalenceClassComponentNameFromComponentIndex(ci) != cr.name) continue;
												const string cname = mt->getComponentName(ci);
												if (usedRuntimeSites.count(cname) == 0) {
													candidates.push_back(cname);
												}
											}
											if (candidates.size() != 1) {
												cerr << "Arrhenius rule " << rxnName
												     << " has ambiguous symmetric context on component '" << cr.name << "'." << endl;
												return false;
											}
											runtimeName = candidates.front();
										}
									}
									usedRuntimeSites.insert(runtimeName);

									ArrheniusRuleSiteConstraint sc;
									sc.reactantIdx = slotIdx;
									sc.compName = runtimeName;
									if (hasState) sc.stateName = cr.state;
									sc.requireEmpty = requireEmpty && !hasExplicitBond;
									sc.requireBound = requireBound && !hasExplicitBond;
									if (hasExplicitBond) {
										const XmlMolRec &pMol = allMols[bpIt->second.first];
										const XmlCompRec &pComp = pMol.comps[bpIt->second.second];
										sc.partnerType = pMol.name;
										sc.partnerComp = pComp.name;
										sc.partnerCompartment = pMol.compartment;
										for (const auto &pc : pMol.comps) {
											if (!pc.state.empty() && pc.state != "?" && pc.state != "*") {
												sc.partnerStates.emplace_back(pc.name, pc.state);
											}
										}
									}
									xmlRuleCtx.siteConstraints.push_back(std::move(sc));
								}
							}
							return true;
						};

						bool expanded = false;
						if (addBondCount == 1 && (ts->getNreactants() == 2 || ts->getNreactants() == 1)) {
							MoleculeType *mt0 = addBondType1 ? addBondType1 : ts->getTemplateMolecule(0)->getMoleculeType();
							MoleculeType *mt1 = addBondType2 ? addBondType2 : (ts->getNreactants() > 1 ? ts->getTemplateMolecule(1)->getMoleculeType() : NULL);
							xmlRuleCtx.isIntramolecularBinding = (ts->getNreactants() == 1);
							std::set<string> centerIds;
							std::map<string, int> centerIdToSlot;
							if (!addBondSite1Id.empty()) { centerIds.insert(addBondSite1Id); centerIdToSlot[addBondSite1Id] = 0; }
							if (!addBondSite2Id.empty()) { centerIds.insert(addBondSite2Id); centerIdToSlot[addBondSite2Id] = 1; }
							if (!populateXmlArrheniusContext(centerIds, centerIdToSlot, {{0, addBondSite1}, {1, addBondSite2}})) {
								delete ts;
								return false;
							}
							expanded = NFinput::createExpandedBindingReactions(
								rxnName, rule_phi, Ea0, mt0,
								addBondSite1, mt1, addBondSite2,
								s, parameter, allowedStates, blockSameComplexBinding, verbose,
								reaction_count, includeReverse, addBondSite1, addBondSite2, rule_drivingWork, true, xmlRuleCtx);
						} else if (deleteBondCount == 1) {
							xmlRuleCtx.separatesProducts = deleteBondSeparatesProducts;
							xmlRuleCtx.keepsProductsConnected = deleteBondKeepsProductsConnected;
							std::set<string> centerIds;
							std::map<string, int> centerIdToSlot;
							if (!deleteBondSite1Id.empty()) { centerIds.insert(deleteBondSite1Id); centerIdToSlot[deleteBondSite1Id] = 0; }
							if (!deleteBondSite2Id.empty()) { centerIds.insert(deleteBondSite2Id); centerIdToSlot[deleteBondSite2Id] = 1; }
							if (!populateXmlArrheniusContext(centerIds, centerIdToSlot, {{0, deleteBondSite1}, {1, deleteBondSite2}})) {
								delete ts;
								return false;
							}
							bool paired = false;
							if constexpr (std::is_same_v<Element, TiXmlElement>)
								if (!bng3EnergyRule)
									paired = isPairedArrheniusUnbindingDirection(pRxnRule);
							if (!paired) {
								rule_phi = 1.0 - rule_phi;
								if (xmlRuleCtx.phiExpr) {
									auto origPhi = xmlRuleCtx.phiExpr;
									xmlRuleCtx.phiExpr = [origPhi]() -> double { return 1.0 - origPhi(); };
								}
								rule_drivingWork = -rule_drivingWork;
								if (xmlRuleCtx.drivingWorkExpr) {
									auto origWork = xmlRuleCtx.drivingWorkExpr;
									xmlRuleCtx.drivingWorkExpr = [origWork]() -> double { return -origWork(); };
								}
							}
							expanded = NFinput::createExpandedBindingReactions(
								rxnName, rule_phi, Ea0, deleteBondType1, deleteBondSite1,
								deleteBondType2, deleteBondSite2, s, parameter, allowedStates,
								blockSameComplexBinding, verbose, reaction_count,
								true, deleteBondSite1, deleteBondSite2, rule_drivingWork, false, xmlRuleCtx);
						} else if (arrheniusStateChangeCount == 1 && arrheniusStateMoleculeType &&
								!arrheniusStateFrom.empty() && !arrheniusStateTo.empty() &&
								arrheniusStateTo != "PLUS" && arrheniusStateTo != "MINUS") {
							std::set<string> centerIds;
							std::map<string, int> centerIdToSlot;
							if (!arrheniusStateSiteId.empty()) { centerIds.insert(arrheniusStateSiteId); centerIdToSlot[arrheniusStateSiteId] = 0; }
							if (!populateXmlArrheniusContext(centerIds, centerIdToSlot, {{0, arrheniusStateComponent}})) {
								delete ts;
								return false;
							}
							if constexpr (std::is_same_v<Element, TiXmlElement>) {
								if (!bng3EnergyRule && isReverseArrheniusStateDirection(pRxnRule)) {
									rule_phi = 1.0 - rule_phi;
									auto origPhi = xmlRuleCtx.phiExpr;
									xmlRuleCtx.phiExpr = [origPhi]() -> double { return 1.0 - origPhi(); };
								}
							}
							expanded = NFinput::createExpandedStateChangeReactions(
								rxnName, rule_phi, Ea0, arrheniusStateMoleculeType,
								arrheniusStateComponent, arrheniusStateFrom, arrheniusStateTo,
								s, blockSameComplexBinding, verbose, reaction_count,
								includeReverse, arrheniusStateComponent, rule_drivingWork, xmlRuleCtx);
						}
						if (!expanded) {
							cerr << "Could not expand Arrhenius rule " << rxnName << "." << endl;
							delete ts;
							return false;
						}
						// Carry rule-level flags, reactant filters, and {MatchOnce} onto
						// every expanded reaction, remapping binding reactant indices when
						// AddBond orders reactants differently from the rule (#196).
						bool anyMatchOnce = false;
						for (size_t i = 0; i < matchOnceList.size(); ++i)
							if (matchOnceList[i]) anyMatchOnce = true;
						const unsigned int nRuleReactants = ts->getNreactants();
						vector<int> expandedIndexOf(nRuleReactants, -1);
						if (nRuleReactants == 1) {
							expandedIndexOf[0] = 0;
						} else if (nRuleReactants == 2 && addBondCount == 1) {
							auto reactantOfSite = [&](const string &siteId) -> int {
								for (auto it = reactantIndexMap.begin(); it != reactantIndexMap.end(); ++it) {
									const string prefix = it->first + "_";
									if (siteId.compare(0, prefix.size(), prefix) == 0) return it->second;
								}
								return -1;
							};
							const int r1 = reactantOfSite(addBondSite1Id);
							const int r2 = reactantOfSite(addBondSite2Id);
							if (r1 >= 0 && r2 >= 0 && r1 != r2) {
								expandedIndexOf[static_cast<size_t>(r1)] = 0;
								expandedIndexOf[static_cast<size_t>(r2)] = 1;
							}
						}
						const auto &reactions = s->getAllReactionsRef();
						for (std::size_t index = firstNewReaction; index < reactions.size(); ++index) {
							auto *reaction = reactions[index];
							reaction->setTotalRateFlag(totalRateFlag);
							if (anyMatchOnce || ts->hasReactantFilters()) {
								bool mapped = (reaction->getNumOfReactants() == static_cast<int>(nRuleReactants));
								for (unsigned int r = 0; mapped && r < nRuleReactants; ++r)
									if (expandedIndexOf[r] < 0) mapped = false;
								if (mapped && ts->hasReactantFilters())
									mapped = reaction->getTransformationSet()->copyReactantFiltersFrom(ts, expandedIndexOf);
								if (!mapped) {
									cerr << "Arrhenius rule " << rxnName << " has reactant filters or {MatchOnce} "
									     << "that cannot be carried onto its expanded reactions." << endl;
									delete ts;
									return false;
								}
								for (unsigned int r = 0; r < nRuleReactants && r < matchOnceList.size(); ++r)
									if (matchOnceList[r]) reaction->setMatchOnce(static_cast<unsigned int>(expandedIndexOf[r]), true);
							}
						}
						delete ts;
						continue;
					}
					else if(rateLawType=="Ele")
					{
						//Create the Elementary Reaction...
						ts->finalize();

						// decide if we need a basic or population reaction
						r = new BasicRxnClass(rxnName,0,"",ts,s);



						//Make sure that the rate constant exists
						Element *pListOfRateConstants = pRateLaw->FirstChildElement("ListOfRateConstants");
						if(!pListOfRateConstants) {
							cerr<<"Elementry Rate Law definition for "<<rxnName<<" does not have listOfRateConstants specified!  Quiting"<<endl;
							return false;
						}
						Element *pRateConstant = pListOfRateConstants->FirstChildElement("RateConstant");
						if(!pRateConstant) {
							cerr<<"Elementry Rate Law definition for "<<rxnName<<" does not have RateConstants specified!  Quiting"<<endl;
							return false;
						} else {

							//Get the rate constant value
							string rateValue;
							if(!pRateConstant->Attribute("value")) {
								cerr<<"Elementry Rate Law definition for "<<rxnName<<" does not have a valid RateConstant value!  Quiting"<<endl;
								return false;
							} else {
								rateValue = pRateConstant->Attribute("value");
							}

							//Try to parse it into a double value or look it up in the parameter map
							double rate=0; bool usedParam = false; string rateValueParameterName = "";
							/* Parameter names are the common case; test the number form
							 * without throwing (the exception path dominated rule parsing). */
							if (!NFutil::tryConvertToDouble(rateValue, rate)) {
								if(parameter.find(rateValue)==parameter.end()) {
									cerr<<"Could not find parameter: "<<rateValue<<" when reading rate for rxn "<<rxnName <<". Quitting"<<endl;
									delete r;
									return false;
								}
								rate = parameter.find(rateValue)->second;
								usedParam = true;
								rateValueParameterName = rateValue;
							}
							if(!(rate >= 0)) {
								cerr<<"Elementary Rate Law definition for "<<rxnName<<" has a negative or non-numeric rate constant: "<<rateValue;
								if(usedParam) cerr<<" (has value: "<<rate<<")";
								cerr<<". Quitting"<<endl;
								return false;
							}
							if(verbose) {
								cout<<"\t\t\t\t...setting elementary rate to be: "<<rateValue;
								if(usedParam) cout<<" (has value: "<<rate<<")";
								cout<<endl;
							}

							if (!std::isfinite(rate) || rate < 0.0) {
								cerr << "Rate Law Ele constant must be finite and nonnegative for reaction "
								     << rxnName << "." << endl;
								delete r;
								return false;
							}
							r->setBaseRate(rate,rateValueParameterName);
                            if (const char *expression = pRateConstant->Attribute("bng3Expression")) {
                                bindStaticRateExpression(*r, *s, bng::parser::parseExpression(expression));
                            }
						}

						pRateConstant = pRateConstant->NextSiblingElement("RateConstant");
						if(pRateConstant!=NULL) {
							cout<<"\n\n!!Warning:: Multiple RateConstant tags present for RateLaw definition of "<<rxnName<<"."<<endl;
							cout<<"Only the first RateConstant given will be used..."<<endl;
						}
					}
					else if(rateLawType=="Function") {

						//make sure the function has a name
						if(!pRateLaw->Attribute("name")) {
							cerr<<"!!Error:: ReactionRule "<<rxnName<<" rate law specification Function: cannot read 'name' attribute!"<<endl;
							return false;
						}

						//check whether or not we have any arguments to determine if we are
						//a local or global function...
						bool isGlobal = true;
						vector <string> funcArgs;
						Element *pListOfArgs = pRateLaw->FirstChildElement("ListOfArguments");
						if(pListOfArgs) {
							Element *pArg;
							for ( pArg = pListOfArgs->FirstChildElement("Argument"); pArg != 0; pArg = pArg->NextSiblingElement("Argument"))
							{
								if(!pArg->Attribute("id") || !pArg->Attribute("type") || !pArg->Attribute("value") ) {
									cerr<<"!!Error:: ReactionRule "<<rxnName<<" rate law specification Function: Argument tag \n";
									cerr<<"must have id, type and value attributes defined!"<<endl;
									return false;
								}
								string argId = pArg->Attribute("id");
								string argType = pArg->Attribute("type");
								string argValue = pArg->Attribute("value");
								funcArgs.push_back(argId);

								//cout<<"found argument:"<<argId<<" of type "<<argType<<" which points to "<<argValue<<endl;
								isGlobal=false;

								// Let's find out what object this argument points to..
								if ( argValue.find("_M")!=string::npos ){
									// this appears to be a molecule reference
									// ..make sure the molecule reference is good
									if( reactants.find(argValue)!=reactants.end() ) {
										// found good molecule reference!
										ts->addLocalFunctionReference(reactants.find(argValue)->second,argId,LocalFunction::MOLECULE);
										if(verbose) {cout<<"\t\t\t\tScope of tag "<< argId <<" is MOLECULE (argValue="<<argValue<<")"<<endl; }
									}
									else {
										cerr<<"!!Error:: ReactionRule "<<rxnName<<" rate law specification Function:\n"
												<<" cannot find referent "<<argId<<" for local function tag "<<argValue<<"."<<endl;
										return false;
									}
								}
								else if ( argValue.find("_RP")!=string::npos ) {
									// this appears to be a pattern ("species") reference
									// ..make sure the pattern reference is good
									if ( comps.find(argValue)!=comps.end() ) {
										// found good pattern reference!
										component c = comps.find(argValue)->second;
										ts->addLocalFunctionReference(c.t,argId,LocalFunction::SPECIES);
										if(verbose) {cout<<"\t\t\t\tScope of tag "<<argId<<" is SPECIES  (argValue="<<argValue<<")"<<endl; }
									}
									else {
										cerr<<"!!Error:: ReactionRule "<<rxnName<<" rate law specification Function:\n"
												<<" cannot find referent "<<argId<<" for local function tag "<<argValue<<"."<<endl;
										return false;
									}
								}

							}
						}

						//cout<<"found args (in vector):"<<endl;
						//for(int i=0; i<funcArgs.size(); i++) {
						//	cout<<funcArgs.at(i)<<endl;
						//}

						if(isGlobal)
						{
							string functionName = pRateLaw->Attribute("name");
							s->useTimeTablesReadBy(functionName);
							GlobalFunction *gf = s->getGlobalFunctionByName(functionName);
							if(gf!=NULL) {
								ts->finalize();
								r=new FunctionalRxnClass(rxnName,gf,ts,s);
							} else {
								CompositeFunction *cf = s->getCompositeFunctionByName(functionName);
								if(cf==NULL) {
									cerr<<"When parsing reaction: '"<<rxnName<<"', could not identify function: '"<<functionName<<"' in\n";
									cerr<<"the system.  Therefore, I must abort."<<endl;
									return false;
								}
								if (refuseReactantCountBeyondRule(s, rxnName, functionName, ts)) {
									delete ts;
									return false;
								}
								ts->finalize();
								r=new FunctionalRxnClass(rxnName,cf,ts,s);
							}
						} else {
							if (totalRateFlag) {
								cerr << "Error!! TotalRate keyword is not compatible with local functions for ReactionRule "
								     << rxnName << "." << endl;
								delete ts;
								return false;
							}

							string functionName = pRateLaw->Attribute("name");
							s->useTimeTablesReadBy(functionName);
							CompositeFunction *composite = s->getCompositeFunctionByName(functionName);
							LegacyCompositeDOR2 legacyDOR2;
							int distinctLocalRefReactants = 0;
							for (unsigned int rIdx = 0; rIdx < ts->getNreactants(); ++rIdx) {
								for (int tIdx = 0; tIdx < ts->getNumOfTransformations(rIdx); ++tIdx) {
									if ((unsigned)ts->getTransformation(rIdx, tIdx)->getType() ==
											TransformationFactory::LOCAL_FUNCTION_REFERENCE) {
										++distinctLocalRefReactants;
										break;
									}
								}
							}
							if (distinctLocalRefReactants == 2 &&
									parseLegacyCompositeDOR2(composite, s, legacyDOR2)) {
								if (refuseReactantCountBeyondRule(s, rxnName, functionName, ts)) {
									delete ts;
									return false;
								}
								s->useTimeTablesReadBy(legacyDOR2.functionName1);
								s->useTimeTablesReadBy(legacyDOR2.functionName2);
								if (funcArgs.size() != 2 ||
										find(funcArgs.begin(), funcArgs.end(), legacyDOR2.argument1) == funcArgs.end() ||
										find(funcArgs.begin(), funcArgs.end(), legacyDOR2.argument2) == funcArgs.end()) {
									cerr << "Error: legacy DOR2 rate law '" << functionName
									     << "' has invalid reaction arguments." << endl;
									return false;
								}

								const auto ensureLocalWrapper = [&](const string &localName,
															 const string &argument) -> CompositeFunction * {
									if (s->getLocalFunctionByName(localName) == NULL) return NULL;
									auto *wrapper = s->getCompositeFunctionByName(localName);
									if (wrapper == NULL) {
										vector <string> calledFunctions(1, localName);
										vector <string> wrapperArgs(1, argument);
										vector <string> wrapperParams;
										wrapper = new CompositeFunction(
											s, localName, localName + "(" + argument + ")",
											calledFunctions, wrapperArgs, wrapperParams);
										if (!s->addCompositeFunction(wrapper)) {
											delete wrapper;
											return NULL;
										}
										wrapper->finalizeInitialization(s);
									} else if (wrapper->getNumOfArgs() != 1 ||
											wrapper->getArgName(0) != argument) {
										return NULL;
									}
									return wrapper;
								};

								CompositeFunction *cf1 = ensureLocalWrapper(
									legacyDOR2.functionName1, legacyDOR2.argument1);
								CompositeFunction *cf2 = ensureLocalWrapper(
									legacyDOR2.functionName2, legacyDOR2.argument2);
								if (cf1 == NULL || cf2 == NULL) {
									cerr << "Error: could not resolve legacy DOR2 factors for '"
									     << functionName << "'." << endl;
									return false;
								}

								vector <string> funcArgs1(1, legacyDOR2.argument1);
								vector <string> funcArgs2(1, legacyDOR2.argument2);
								ts->finalize();
								r = new DOR2RxnClass(
									rxnName, 1, "", ts, cf1, cf2, funcArgs1, funcArgs2, s);
							} else {
							LocalFunction *lf = s->getLocalFunctionByName(functionName);
							if(lf!=NULL) {
				// The XML writer may retain the source-level local
				// function name. DOR reactions consume a composite
				// pointer, so create the same thin wrapper used by the
				// direct adapter and the FunctionProduct loader path.
				if (funcArgs.size() != 1) {
					cerr<<"Error: local function '"<<functionName
					    <<"' must have exactly one reaction argument."<<endl;
					return false;
				}
				if (s->getCompositeFunctionByName(functionName) == NULL) {
					vector <string> calledFunctions(1, functionName);
					vector <string> wrapperArgs(1, funcArgs.front());
					vector <string> wrapperParams;
					CompositeFunction *wrapper = new CompositeFunction(
						s, functionName,
						functionName+"("+funcArgs.front()+")",
						calledFunctions, wrapperArgs, wrapperParams);
					s->addCompositeFunction(wrapper);
					wrapper->finalizeInitialization(s);
				}
			}

							if (refuseReactantCountBeyondRule(s, rxnName, functionName, ts)) {
								delete ts;
								return false;
							}

							ts->finalize();
							CompositeFunction *cf = s->getCompositeFunctionByName(functionName);
			if (cf == NULL) {
				cerr<<"Error: could not resolve local-function wrapper '"
				    <<functionName<<"'."<<endl;
				return false;
							}
							r=new DORRxnClass(rxnName,1,"",ts,cf,funcArgs,s);
							}
						}
					}
					else if(rateLawType=="FunctionProduct") {
						if (totalRateFlag) {
							cerr << "Error!! TotalRate keyword is not compatible with local functions for ReactionRule "
							     << rxnName << "." << endl;
							delete ts;
							return false;
						}

						//make sure the function1 has a name
						if(!pRateLaw->Attribute("name1")) {
							cerr<<"!!Error:: ReactionRule "<<rxnName<<" rate law specification Function: cannot read 'name' attribute!"<<endl;
							return false;
						}

						//make sure the function2 has a name
						if(!pRateLaw->Attribute("name2")) {
							cerr<<"!!Error:: ReactionRule "<<rxnName<<" rate law specification Function: cannot read 'name' attribute!"<<endl;
							return false;
						}

						//find argument1
						vector <string> funcArgs1;
						Element *pListOfArgs1 = pRateLaw->FirstChildElement("ListOfArguments1");
						if(pListOfArgs1)
						{
							Element *pArg;
							for ( pArg = pListOfArgs1->FirstChildElement("Argument"); pArg != 0; pArg = pArg->NextSiblingElement("Argument"))
							{
								if(!pArg->Attribute("id") || !pArg->Attribute("type") || !pArg->Attribute("value") ) {
									cerr<<"!!Error:: ReactionRule "<<rxnName<<" rate law specification Function: Argument tag \n";
									cerr<<"must have id, type and value attributes defined!"<<endl;
									return false;
								}
								string argId = pArg->Attribute("id");
								string argType = pArg->Attribute("type");
								string argValue = pArg->Attribute("value");
								funcArgs1.push_back(argId);

								//Get the template molecule we are referring to
								//add a reference to it with the given name
								if(comps.find(argValue)!=comps.end()){
									component c = comps.find(argValue)->second;
									ts->addLocalFunctionReference(c.t,argId,LocalFunction::SPECIES);
									if(verbose) {cout<<"\t\t\t\tScope is SPECIES"<<endl; }
									//exit(1); // set all local functions to allow species scope here!!
								}

								if(reactants.find(argValue)!=reactants.end())
								{
									ts->addLocalFunctionReference(reactants.find(argValue)->second,argId,LocalFunction::MOLECULE);
									if(verbose) {cout<<"\t\t\t\tScope is MOLECULE"<<endl; }
								}
							}
						}

						//find argument2
						vector <string> funcArgs2;
						Element *pListOfArgs2 = pRateLaw->FirstChildElement("ListOfArguments2");
						if(pListOfArgs2)
						{
							Element *pArg;
							for ( pArg = pListOfArgs2->FirstChildElement("Argument"); pArg != 0; pArg = pArg->NextSiblingElement("Argument"))
							{
								if(!pArg->Attribute("id") || !pArg->Attribute("type") || !pArg->Attribute("value") ) {
									cerr<<"!!Error:: ReactionRule "<<rxnName<<" rate law specification Function: Argument tag \n";
									cerr<<"must have id, type and value attributes defined!"<<endl;
									return false;
								}
								string argId = pArg->Attribute("id");
								string argType = pArg->Attribute("type");
								string argValue = pArg->Attribute("value");
								funcArgs2.push_back(argId);

								//Get the template molecule we are referring to
								//add a reference to it with the given name
								if(comps.find(argValue)!=comps.end()){
									component c = comps.find(argValue)->second;
									ts->addLocalFunctionReference(c.t,argId,LocalFunction::SPECIES);
									if(verbose) {cout<<"\t\t\t\tScope is SPECIES"<<endl; }
									//exit(1); // set all local functions to allow species scope here!!
								}

								if(reactants.find(argValue)!=reactants.end())
								{
									ts->addLocalFunctionReference(reactants.find(argValue)->second,argId,LocalFunction::MOLECULE);
									if(verbose) {cout<<"\t\t\t\tScope is MOLECULE"<<endl; }
								}
							}
						}

						if ( funcArgs1.size() < 1 )
						{
							cout<<"Error!! FunctionProduct ratelaw is missing argument for function1."<<endl;
							throw std::runtime_error("NFsim XML input error at line 4677");
						}

						if ( funcArgs2.size() < 1 )
						{
							cout<<"Error!! FunctionProduct ratelaw is missing argument for function2."<<endl;
							throw std::runtime_error("NFsim XML input error at line 4683");
						}

						//cout << "n_funcArgs1: " << funcArgs1.size() << endl;
						//cout << "n_funcArgs2: " << funcArgs2.size() << endl;

						string functionName1 = pRateLaw->Attribute("name1");
						LocalFunction *lf1 = s->getLocalFunctionByName(functionName1);
						if(lf1 != NULL) {
							// FunctionProduct stores its factors as composite-function
							// pointers, but a source-level one-argument local function is
							// also a valid factor.  Create the same thin wrapper used by
							// the direct AST adapter instead of aborting the XML path.
							if (funcArgs1.size() != 1) {
								cerr<<"!!Error: FunctionProduct local function '"<<functionName1
								    <<"' must have exactly one argument."<<endl;
								return false;
							}
							if (s->getCompositeFunctionByName(functionName1) == NULL) {
								vector <string> calledFunctions1(1, functionName1);
								vector <string> wrapperArgs1(1, funcArgs1.front());
								vector <string> wrapperParams1;
								CompositeFunction *wrapper1 = new CompositeFunction(
									s, functionName1,
									functionName1+"("+funcArgs1.front()+")",
									calledFunctions1, wrapperArgs1, wrapperParams1);
								s->addCompositeFunction(wrapper1);
								wrapper1->finalizeInitialization(s);
							}
						}

						string functionName2 = pRateLaw->Attribute("name2");
						LocalFunction *lf2 = s->getLocalFunctionByName(functionName2);
						if(lf2 != NULL) {
							if (funcArgs2.size() != 1) {
								cerr<<"!!Error: FunctionProduct local function '"<<functionName2
								    <<"' must have exactly one argument."<<endl;
								return false;
							}
							if (s->getCompositeFunctionByName(functionName2) == NULL) {
								vector <string> calledFunctions2(1, functionName2);
								vector <string> wrapperArgs2(1, funcArgs2.front());
								vector <string> wrapperParams2;
								CompositeFunction *wrapper2 = new CompositeFunction(
									s, functionName2,
									functionName2+"("+funcArgs2.front()+")",
									calledFunctions2, wrapperArgs2, wrapperParams2);
								s->addCompositeFunction(wrapper2);
								wrapper2->finalizeInitialization(s);
							}
						}

						s->useTimeTablesReadBy(functionName1);
						s->useTimeTablesReadBy(functionName2);
						if (refuseReactantCountBeyondRule(s, rxnName, functionName1, ts) ||
							refuseReactantCountBeyondRule(s, rxnName, functionName2, ts)) {
							delete ts;
							return false;
						}
						ts->finalize();
						CompositeFunction *cf1 = s->getCompositeFunctionByName(functionName1);
						CompositeFunction *cf2 = s->getCompositeFunctionByName(functionName2);
						if (cf1 == NULL || cf2 == NULL) {
							cerr<<"!!Error: FunctionProduct could not resolve both composite factors."<<endl;
							return false;
						}

						r=new DOR2RxnClass(rxnName,1,"",ts,cf1,cf2,funcArgs1,funcArgs2,s);

					}
					else if(rateLawType=="MM") {
						//Make sure that the rate constant exists
						Element *pListOfRateConstants = pRateLaw->FirstChildElement("ListOfRateConstants");
						if(!pListOfRateConstants) {
							cerr<<"Michaelis-Menten Rate Law definition for "<<rxnName<<" does not have a ListOfRateConstants tag!  Quiting"<<endl;
							delete ts;
							return false;
						} else {
							double kcat=0;
							double Km=0;
							string kcatParameterName = "";
							string kmParameterName = "";
							std::function<double()> kcatExpression;
							std::function<double()> kmExpression;

							//We should always get the catalytic rate (kcat) first!
							Element *pRateConstant = pListOfRateConstants->FirstChildElement("RateConstant");
							if(!pRateConstant) {
								cerr<<"Michaelis-Menten Law definition for "<<rxnName<<" does not have kcat value defined!  Quiting"<<endl;
								delete ts;
								return false;
							} else {
								//Get the rate constant value
								string kcatName;
								if(!pRateConstant->Attribute("value")) {
									cerr<<"Michaelis-Menten Rate Law definition for "<<rxnName<<" does not have a valid kcat RateConstant 'value'!  Quiting"<<endl;
									delete ts;
									return false;
								} else {
									kcatName = pRateConstant->Attribute("value");
									bool usedParam = false;
									if (!NFutil::tryConvertToDouble(kcatName, kcat)) {
										if(parameter.find(kcatName)==parameter.end()) {
											cerr<<"Could not find parameter: "<<kcatName<<" when reading kcat rate for rxn "<<rxnName <<". Quitting"<<endl;
											delete ts;
											return false;
										}
										kcat = parameter.find(kcatName)->second;
										usedParam = true;
										kcatParameterName = kcatName;
									}
									if (!std::isfinite(kcat) || kcat < 0.0) {
										cerr << "Michaelis-Menten Rate Law kcat must be finite and nonnegative for reaction "
										     << rxnName << "." << endl;
										delete ts;
										return false;
									}
									if (const char *expr = pRateConstant->Attribute("bng3Expression")) {
										kcatExpression = makeXmlRateExpression(s, expr);
									}
									if(verbose) {
										cout<<"\t\t\t\t...setting kcat rate to be: "<<kcatName;
										if(usedParam) cout<<" (has value: "<<kcat<<")";
										cout<<endl;
									}
								}
							}

							//Now, do the same thing for the Michaelis constant (Km)
							pRateConstant = pRateConstant->NextSiblingElement("RateConstant");
							if(!pRateConstant) {
								cerr<<"Michaelis-Menten Law definition for "<<rxnName<<" does not have Km value defined!  Quiting"<<endl;
								delete ts;
								return false;
							} else {
								//Get the rate constant value
								string KmName;
								if(!pRateConstant->Attribute("value")) {
									cerr<<"Michaelis-Menten Rate Law definition for "<<rxnName<<" does not have a valid Km RateConstant 'value'!  Quiting"<<endl;
									delete ts;
									return false;
								} else {
									KmName = pRateConstant->Attribute("value");
									bool usedParam = false;
									if (!NFutil::tryConvertToDouble(KmName, Km)) {
										if(parameter.find(KmName)==parameter.end()) {
											cerr<<"Could not find parameter: "<<KmName<<" when reading Km rate for rxn "<<rxnName <<". Quitting"<<endl;
											delete ts;
											return false;
										}
										Km = parameter.find(KmName)->second;
										usedParam = true;
										kmParameterName = KmName;
									}
									if (!std::isfinite(Km) || Km < 0.0) {
										cerr << "Michaelis-Menten Rate Law Km must be finite and nonnegative for reaction "
										     << rxnName << "." << endl;
										delete ts;
										return false;
									}
									if (const char *expr = pRateConstant->Attribute("bng3Expression")) {
										kmExpression = makeXmlRateExpression(s, expr);
									}
									if(verbose) {
										cout<<"\t\t\t\t...setting Km rate to be: "<<KmName;
										if(usedParam) cout<<" (has value: "<<Km<<")";
										cout<<endl;
									}
								}
							}

							//Finally, we can make the actual reaction
							ts->finalize();
							r = new MMRxnClass(rxnName,kcat,Km,ts,s);
							// Keep parameter-backed kcat/Km refreshable via
							// setParameter()+update() (ruleworld/nfsim#105).
							auto *mm = static_cast<MMRxnClass*>(r);
							mm->setRateParameterNames(kcatParameterName, kmParameterName);
							if (kcatExpression || kmExpression) {
								mm->setRateExpressions(std::move(kcatExpression), std::move(kmExpression));
							}
						}
					}
					else if(rateLawType=="Sat" || rateLawType=="Hill") {
						// Sat(k0,K1,...,KN) and Hill(Vmax,Kh,n) are total-rate
						// laws.  Keep the constants symbolic in XML, but resolve them
						// once here just as the existing MM loader does.
						if (totalRateFlag) {
							cerr << "Rate Law " << rateLawType << " is not compatible with "
							     << "the TotalRate convention for reaction " << rxnName << "." << endl;
							delete ts;
							return false;
						}
						if (ts->getNreactants() == 0) {
							cerr << "Rate Law " << rateLawType << " requires at least one reactant "
							     << "for reaction " << rxnName << "." << endl;
							delete ts;
							return false;
						}

						Element *pListOfRateConstants =
							pRateLaw->FirstChildElement("ListOfRateConstants");
						if (!pListOfRateConstants) {
							cerr << "Rate Law " << rateLawType << " definition for " << rxnName
							     << " does not have a ListOfRateConstants tag!  Quitting" << endl;
							delete ts;
							return false;
						}

						vector<double> constants;
						vector<string> constantParameterNames;
						vector<std::function<double()>> constantExpressions;
						for (Element *pRateConstant =
							 pListOfRateConstants->FirstChildElement("RateConstant");
							 pRateConstant != 0;
							 pRateConstant = pRateConstant->NextSiblingElement("RateConstant")) {
							if (!pRateConstant->Attribute("value")) {
								cerr << "Rate Law " << rateLawType << " definition for " << rxnName
								     << " has a RateConstant without a value!  Quitting" << endl;
								delete ts;
								return false;
							}
							const string valueName = pRateConstant->Attribute("value");
							double value = 0.0;
							string valueParameterName = "";
							if (!NFutil::tryConvertToDouble(valueName, value)) {
								const auto parameterIt = parameter.find(valueName);
								if (parameterIt == parameter.end()) {
									cerr << "Could not find parameter: " << valueName
									     << " when reading " << rateLawType << " rate for rxn "
									     << rxnName << ". Quitting" << endl;
									delete ts;
									return false;
								}
								value = parameterIt->second;
								valueParameterName = valueName;
							}
							if (!std::isfinite(value) || value < 0.0) {
								cerr << "Rate Law " << rateLawType << " constants must be finite "
								     << "and nonnegative for reaction " << rxnName << "." << endl;
								delete ts;
								return false;
							}
							constants.push_back(value);
							constantParameterNames.push_back(valueParameterName);
							constantExpressions.push_back(
								makeXmlRateExpression(s, pRateConstant->Attribute("bng3Expression")));
						}

						if ((rateLawType == "Sat" &&
							 (constants.size() < 2 ||
							  constants.size() > static_cast<std::size_t>(ts->getNreactants()) + 1)) ||
							(rateLawType == "Hill" && constants.size() != 3)) {
							cerr << "Rate Law " << rateLawType << " has an invalid number of "
							     << "constants for reaction " << rxnName << "." << endl;
							delete ts;
							return false;
						}

						ts->finalize();
						if (rateLawType == "Sat") {
							auto *sat = new SatRxnClass(rxnName, constants, ts, s);
							sat->setConstantParameterNames(constantParameterNames);
							sat->setConstantExpressions(std::move(constantExpressions));
							r = sat;
						} else {
							auto *hill = new HillRxnClass(
								rxnName, constants[0], constants[1], constants[2], ts, s);
							hill->setConstantParameterNames(constantParameterNames);
							hill->setConstantExpressions(std::move(constantExpressions));
							r = hill;
						}
					}

					////  To extend NFsim to parse more rate law types, add an extra else if clause here to catch the rate law
					////  by its name.

					else {
						cerr<<"!! I cannot yet interpret a Rate Law of 'type': "<<rateLawType<<".\n";
						cerr<<"  Remember, an elementry reaction needs to be specified as 'Ele' (case sensitive),"<<endl;
						cerr<<"  a Michaelis-Menten reaction should be specified as 'MM', and"<<endl;
						cerr<<"  a functional reaction should be specified as 'Functional'."<<endl;
						cerr<<"Quitting."<<endl;
						delete ts;
						return false;
					}
				} // end to the else statement that parses the rate law.

				if(r==0) {
					cout<<"\n!! Warning!! Unable to create a reaction for some reason!!\n\n"<<endl;
				} else {
            // Check and apply matchOnce
            bool hasMatchOnce = false;
            unsigned int matchOnceSize = matchOnceList.size();
            for (unsigned int i = 0; i < matchOnceSize; i++) {
                if (matchOnceList[i]) hasMatchOnce = true;
            }

            // ReactionClass::fire() thins a MatchOnce reactant to once per
            // complex whatever the rate law, so a local function (DOR) rule
            // takes it as any other rule does.
            if (hasMatchOnce) {
                unsigned int nReactants = r->getNumOfReactants();
                for (unsigned int i = 0; i < nReactants; i++) {
                    if (i < matchOnceSize) {
                        r->setMatchOnce(i, matchOnceList[i]);
                    }
                }
            }

						// Apply zero-order volume conversion, preserving the
						// rate parameter name so setParameter()+update() rescales
						// (ruleworld/nfsim#105).  applyZeroOrderVolumeScaling()
						// keeps the name and links the product compartment for
						// later refreshes, including functional reactions.
						if (ts->getNreactants() == 0) {
							if (zeroOrderProductComp != NULL) {
								r->applyZeroOrderVolumeScaling(zeroOrderProductComp);
							} else {
								r->volumeConversionFactor = volumeConversion;
								if (r->getRxnType() != ReactionClass::OBS_DEPENDENT_RXN) {
									r->setBaseRate(r->getBaseRate() * volumeConversion, r->getBaseRateParameterName());
								}
							}
						}
						else if (!totalRateFlag && ts->getNreactants() > 1 && s->getNumCompartments() > 0) {
							// BNG2 applies the Rxn.pm 1/product(remaining sizes)
							// unit_conversion to every rate law type, not just
							// elementary ones, so functional/DOR/Sat/Hill/MM
							// reactions need it too.
							const bool hasWildcardCompartment =
								reactantCompartments.size() != static_cast<size_t>(ts->getNreactants()) ||
								std::find(reactantCompartments.begin(), reactantCompartments.end(), static_cast<Compartment *>(NULL)) != reactantCompartments.end();
							vector<Compartment *> converted;
							if (hasWildcardCompartment) {
								// A wildcard reactant may match any compartment.  The
								// conversion is placement-independent only when every
								// compartment shares one static size (e.g. a single
								// compartment); then the factor is 1/size^(n-1) for
								// every match, so repeat one representative.
								double uniformSize = 0.0;
								int uniformDimension = 0;
								if (!s->hasPlacementIndependentCompartmentSizes(uniformSize, uniformDimension)) {
									cerr << "Error: reaction " << rxnName << " has wildcard reactant compartments; "
										 << "NFsim cannot preserve its volume-dependent rate conversion unless the model "
										 << "has a single compartment or every compartment shares one static size." << endl;
									return false;
								}
								Compartment *representative = s->getCompartments().begin()->second;
								converted.assign(static_cast<size_t>(ts->getNreactants()) - 1, representative);
							} else {
								// Anchor preference (Rxn.pm): first surface, else first
								// volume, else first reactant of any other dimension.
								// The remaining reactant compartments multiply the
								// denominator, generalizing Perl's 2-D/3-D-only rule.
								vector<Compartment *> surfaces, volumes, others;
								for (Compartment *compartment : reactantCompartments) {
									if (compartment->getSpatialDimensions() == 2) surfaces.push_back(compartment);
									else if (compartment->getSpatialDimensions() == 3) volumes.push_back(compartment);
									else others.push_back(compartment);
								}
								if (!surfaces.empty()) {
									converted.insert(converted.end(), surfaces.begin() + 1, surfaces.end());
									converted.insert(converted.end(), volumes.begin(), volumes.end());
									converted.insert(converted.end(), others.begin(), others.end());
								} else if (!volumes.empty()) {
									converted.insert(converted.end(), volumes.begin() + 1, volumes.end());
									converted.insert(converted.end(), others.begin(), others.end());
								} else {
									converted.insert(converted.end(), others.begin() + 1, others.end());
								}
							}
							for (Compartment *compartment : converted) {
								double size = compartment->getSize();
								double npqu = s->getNumberPerQuantityUnit();
								if (npqu > 0.0) size *= npqu;
								if (!std::isfinite(size) || size <= 0.0) {
									cerr << "Error: reaction " << rxnName
										 << " uses a non-positive or non-finite reactant compartment volume." << endl;
									return false;
								}
							}
							r->setReactantVolumeCompartments(converted);
						}

					// A parameter-backed zero rate can become positive after
					// an intervention, so it must be registered from the start.
					if (r->getBaseRate() > 0 ||
					    (r->getBaseRate() == 0 && r->hasLiveBaseRate())) {
						s->addReaction(r);
						reaction_name_id_map[rxnName] = reaction_count;
						reaction_count++;
					} else {
						if (verbose) {
							cout << "\n!! Warning !! Rate Law " << r->getName() <<
									" not simulated due to zero base rate!!\n" << endl;
						}
					}
					// Add the reactant and product templates to the reaction class
					r->setAllReactantAndProductTemplates(reactants, products);
					r->setTotalRateFlag(totalRateFlag);
					if (useSymmetryFactor) anyPermUsedExplicitSymFactor = true;
					if (totalRateFlag) ruleHadTotalRate = true;
					if (r->getTransformationSet()->hasSymUnbindingTransform()) anyPermHadSymUnbinding = true;
					if (r->getTransformationSet()->hasSymBindingTransform()) anyPermHadSymBinding = true;
					r->tag();
					s->turnOnTagRxnOutput();
					// Use reaction connectivity flag
					// Set to true if given on the command line
					r->setConnectivityFlag(s->getConnectivityFlag());
					comps.clear();
				}

			} //end loop through all permutations

			int endOfRule = s->getNumOfReactions();
			// If a symmetric-component rule had a symmetric binding/unbinding on its
			// diagonal permutations (e.g. b_0-b_0) without an explicit XML symmetry_factor,
			// every permutation in the orbit (including off-diagonal b_0-b_1 / b_1-b_0)
			// must carry the same 0.5 symmetry factor so asymmetric dimers don't double-fire.
			if (!anyPermUsedExplicitSymFactor && !ruleHadTotalRate &&
			    n_permutations > 1 && endOfRule - firstOfRule == (int)n_permutations &&
			    (anyPermHadSymUnbinding || anyPermHadSymBinding)) {
				for (int idx = firstOfRule; idx < endOfRule; ++idx) {
					s->getReaction(idx)->applySymmetryFactor(0.5);
				}
			}

			// Each permutation holds its share of the matches of a reactant whose
			// symmetric components it permutes.  A reactant counted once per
			// complex (MatchOnce) has to be counted over the permutations that
			// differ from one another in that reactant's components alone; tell
			// each reaction which those are.
			if (n_permutations > 1 && endOfRule - firstOfRule == (int)n_permutations)
			{
				vector <string> prefixes;
				Element *pReactants = pRxnRule->FirstChildElement("ListOfReactantPatterns");
				for (Element *pReactant = pReactants ? pReactants->FirstChildElement("ReactantPattern") : 0;
						pReactant != 0; pReactant = pReactant->NextSiblingElement("ReactantPattern"))
					prefixes.push_back(string(pReactant->Attribute("id") ? pReactant->Attribute("id") : "") + "_");

				vector < vector <string> > signature(n_permutations, vector <string>(prefixes.size()));
				for (unsigned int p = 0; p < n_permutations; p++)
					for (map <string, component>::iterator it = permutations[p].begin(); it != permutations[p].end(); ++it)
						for (unsigned int r = 0; r < prefixes.size(); r++)
							if (it->first.compare(0, prefixes[r].size(), prefixes[r]) == 0)
								signature[p][r] += it->first + "=" + it->second.symPermutationName + ";";

				for (unsigned int p = 0; p < n_permutations; p++)
				{
					vector < vector <ReactionClass *> > siblings(prefixes.size());
					for (unsigned int r = 0; r < prefixes.size(); r++)
						for (unsigned int q = 0; q < n_permutations; q++)
						{
							if (q == p || signature[q][r] == signature[p][r]) continue;
							bool othersAlike = true;
							for (unsigned int r2 = 0; r2 < prefixes.size(); r2++)
								if (r2 != r && signature[q][r2] != signature[p][r2]) othersAlike = false;
							if (othersAlike) siblings[r].push_back(s->getReaction(firstOfRule + q));
						}
					s->getReaction(firstOfRule + p)->setPermutationSiblings(siblings);
				}
			}

		} //end loop through all reaction rules
		if (ruleCursor.failed())
			return false;

		//If we got here, then by golly, I think we have a new reaction rule
		return true;

	} catch (const std::exception& ex) {
		cout<<"caught something when creating reaction rules: "<<ex.what()<<endl;
		return false;
	} catch (...) {
		cout<<"caught something when creating reaction rules.."<<endl;
		return false;
	}

	return false;
}


}

namespace {
struct ArrheniusStateDirection {
	string moleculeType;
	string component;
	string fromState;
	string toState;
	string phi;
	string activationEnergy;
};

static bool getArrheniusStateDirection(TiXmlElement *rule,
		ArrheniusStateDirection &direction)
{
	TiXmlElement *operations = rule ? rule->FirstChildElement("ListOfOperations") : NULL;
	TiXmlElement *stateChange = operations ? operations->FirstChildElement("StateChange") : NULL;
	if (!stateChange || stateChange->NextSiblingElement() ||
		!stateChange->Attribute("site") || !stateChange->Attribute("finalState")) return false;

	const string siteId = stateChange->Attribute("site");
	direction.toState = stateChange->Attribute("finalState");
	TiXmlElement *reactants = rule->FirstChildElement("ListOfReactantPatterns");
	if (!reactants) return false;
	for (TiXmlElement *pattern = reactants->FirstChildElement("ReactantPattern"); pattern;
		 pattern = pattern->NextSiblingElement("ReactantPattern")) {
		TiXmlElement *molecules = pattern->FirstChildElement("ListOfMolecules");
		for (TiXmlElement *molecule = molecules ? molecules->FirstChildElement("Molecule") : NULL;
			 molecule; molecule = molecule->NextSiblingElement("Molecule")) {
			TiXmlElement *components = molecule->FirstChildElement("ListOfComponents");
			for (TiXmlElement *component = components ? components->FirstChildElement("Component") : NULL;
				 component; component = component->NextSiblingElement("Component")) {
				if (!component->Attribute("id") || siteId != component->Attribute("id")) continue;
				if (!molecule->Attribute("name") || !component->Attribute("name") ||
					!component->Attribute("state")) return false;
				direction.moleculeType = molecule->Attribute("name");
				direction.component = component->Attribute("name");
				direction.fromState = component->Attribute("state");
				goto found_source;
			}
		}
	}
	return false;

found_source:
	TiXmlElement *rateLaw = rule->FirstChildElement("RateLaw");
	if (!rateLaw || !rateLaw->Attribute("type") ||
		string(rateLaw->Attribute("type")) != "Arrhenius") return false;
	TiXmlElement *constants = rateLaw->FirstChildElement("ListOfRateConstants");
	TiXmlElement *phi = constants ? constants->FirstChildElement("RateConstant") : NULL;
	TiXmlElement *energy = phi ? phi->NextSiblingElement("RateConstant") : NULL;
	if (!phi || !energy || !phi->Attribute("value") || !energy->Attribute("value")) return false;
	direction.phi = phi->Attribute("value");
	direction.activationEnergy = energy->Attribute("value");
	return true;
}

static bool isReverseArrheniusStateDirection(TiXmlElement *rule)
{
	ArrheniusStateDirection current;
	if (!getArrheniusStateDirection(rule, current)) return false;
	TiXmlElement *list = rule->Parent() ? rule->Parent()->ToElement() : NULL;
	if (!list) return false;
	for (TiXmlElement *candidate = list->FirstChildElement("ReactionRule");
		 candidate && candidate != rule; candidate = candidate->NextSiblingElement("ReactionRule")) {
		ArrheniusStateDirection previous;
		const string reverseName = rule->Attribute("name") ? rule->Attribute("name") : "";
		const string forwardName = candidate->Attribute("name") ? candidate->Attribute("name") : "";
		if (reverseName == "_reverse_" + forwardName &&
			getArrheniusStateDirection(candidate, previous) &&
			previous.moleculeType == current.moleculeType &&
			previous.component == current.component &&
			previous.fromState == current.toState &&
			previous.toState == current.fromState &&
			previous.phi == current.phi &&
			previous.activationEnergy == current.activationEnergy)
			return true;
	}
	return false;
}

struct ArrheniusBondDirection {
	string molecule1, component1, molecule2, component2;
	string phi, activationEnergy;
};

static bool getArrheniusBondDirection(TiXmlElement *rule, const string &operation,
		ArrheniusBondDirection &direction)
{
	TiXmlElement *operations = rule ? rule->FirstChildElement("ListOfOperations") : NULL;
	TiXmlElement *bond = operations ? operations->FirstChildElement(operation.c_str()) : NULL;
	if (!bond || bond->NextSiblingElement() || !bond->Attribute("site1") || !bond->Attribute("site2")) return false;
	TiXmlElement *rateLaw = rule->FirstChildElement("RateLaw");
	if (!rateLaw || !rateLaw->Attribute("type") || string(rateLaw->Attribute("type")) != "Arrhenius") return false;
	TiXmlElement *constants = rateLaw->FirstChildElement("ListOfRateConstants");
	TiXmlElement *phi = constants ? constants->FirstChildElement("RateConstant") : NULL;
	TiXmlElement *energy = phi ? phi->NextSiblingElement("RateConstant") : NULL;
	if (!phi || !energy || !phi->Attribute("value") || !energy->Attribute("value")) return false;
	direction.phi = phi->Attribute("value");
	direction.activationEnergy = energy->Attribute("value");
	string *moleculeNames[] = {&direction.molecule1, &direction.molecule2};
	string *componentNames[] = {&direction.component1, &direction.component2};
	const char *sites[] = {bond->Attribute("site1"), bond->Attribute("site2")};
	for (int endpoint = 0; endpoint < 2; ++endpoint) {
		bool found = false;
		TiXmlElement *reactants = rule->FirstChildElement("ListOfReactantPatterns");
		for (TiXmlElement *pattern = reactants ? reactants->FirstChildElement("ReactantPattern") : NULL;
				pattern && !found; pattern = pattern->NextSiblingElement("ReactantPattern")) {
			TiXmlElement *molecules = pattern->FirstChildElement("ListOfMolecules");
			for (TiXmlElement *molecule = molecules ? molecules->FirstChildElement("Molecule") : NULL;
					molecule && !found; molecule = molecule->NextSiblingElement("Molecule")) {
				TiXmlElement *components = molecule->FirstChildElement("ListOfComponents");
				for (TiXmlElement *component = components ? components->FirstChildElement("Component") : NULL;
						component; component = component->NextSiblingElement("Component")) {
					if (component->Attribute("id") && string(sites[endpoint]) == component->Attribute("id") &&
						molecule->Attribute("name") && component->Attribute("name")) {
						*moleculeNames[endpoint] = molecule->Attribute("name");
						*componentNames[endpoint] = component->Attribute("name");
						found = true;
						break;
					}
				}
			}
		}
		if (!found) return false;
	}
	return true;
}

static bool isPairedArrheniusUnbindingDirection(TiXmlElement *rule)
{
	ArrheniusBondDirection current;
	if (!getArrheniusBondDirection(rule, "DeleteBond", current)) return false;
	TiXmlElement *list = rule->Parent() ? rule->Parent()->ToElement() : NULL;
	if (!list) return false;
	for (TiXmlElement *candidate = list->FirstChildElement("ReactionRule");
			candidate && candidate != rule; candidate = candidate->NextSiblingElement("ReactionRule")) {
		ArrheniusBondDirection previous;
		const string reverseName = rule->Attribute("name") ? rule->Attribute("name") : "";
		const string forwardName = candidate->Attribute("name") ? candidate->Attribute("name") : "";
		if (reverseName != "_reverse_" + forwardName ||
			!getArrheniusBondDirection(candidate, "AddBond", previous) ||
			previous.phi != current.phi || previous.activationEnergy != current.activationEnergy) continue;
		bool sameOrder = previous.molecule1 == current.molecule1 &&
			previous.component1 == current.component1 && previous.molecule2 == current.molecule2 &&
			previous.component2 == current.component2;
		bool reverseOrder = previous.molecule1 == current.molecule2 &&
			previous.component1 == current.component2 && previous.molecule2 == current.molecule1 &&
			previous.component2 == current.component1;
		if (sameOrder || reverseOrder) return true;
	}
	return false;
}
} // namespace

bool NFinput::initReactionRules(
		TiXmlElement * pListOfReactionRules,
		System * s,
		map <string,double> &parameter,
		map<string,int> &allowedStates,
		bool blockSameComplexBinding,
		bool verbose,
		int &suggestedTraversalLimit,
		const string *streamFile,
		const vector <SpeciesSpan> *streamSpans,
		bool buildProductTemplates)
{
	bool hasEquivalentComponents = false;
	for (int mtIndex = 0; mtIndex < s->getNumOfMoleculeTypes(); ++mtIndex) {
		if (s->getMoleculeType(mtIndex)->getNumOfEquivalencyClasses() > 0) {
			hasEquivalentComponents = true;
			break;
		}
	}
	if (streamFile != 0 && streamSpans != 0 && !hasEquivalentComponents) {
		LiteElementCursor ruleCursor(streamFile, streamSpans, "ReactionRule");
		return initReactionRulesBody<LiteXmlElement>(ruleCursor, s, parameter,
				allowedStates, blockSameComplexBinding, verbose, suggestedTraversalLimit,
				buildProductTemplates);
	}
	XmlChildCursor ruleCursor(pListOfReactionRules, "ReactionRule", streamFile, streamSpans);
	return initReactionRulesBody<TiXmlElement>(ruleCursor, s, parameter,
			allowedStates, blockSameComplexBinding, verbose, suggestedTraversalLimit,
			buildProductTemplates);
}

namespace {
int computeXmlPatternAutomorphisms(TiXmlElement *pListOfMols, TiXmlElement *pListOfBonds,
		int *rootStabilizerOut = nullptr) {
	if (!pListOfMols) {
		if (rootStabilizerOut != nullptr) *rootStabilizerOut = 1;
		return 1;
	}
	struct XmlCompNode {
		string id;
		string name;
		string state;
		string numBonds;
	};
	struct XmlMolNode {
		string name;
		string compartment;
		string label;
		vector<XmlCompNode> comps;
	};
	vector<XmlMolNode> mols;
	map<string, pair<int, int>> compById;
	for (TiXmlElement *pMol = pListOfMols->FirstChildElement("Molecule");
			pMol != 0; pMol = pMol->NextSiblingElement("Molecule")) {
		XmlMolNode node;
		node.name = pMol->Attribute("name") ? pMol->Attribute("name") : "";
		node.compartment = pMol->Attribute("compartment") ? pMol->Attribute("compartment") : "";
		node.label = pMol->Attribute("Label") ? pMol->Attribute("Label") : "";
		int mIdx = static_cast<int>(mols.size());
		TiXmlElement *pComps = pMol->FirstChildElement("ListOfComponents");
		if (pComps) {
			for (TiXmlElement *pComp = pComps->FirstChildElement("Component");
					pComp != 0; pComp = pComp->NextSiblingElement("Component")) {
				XmlCompNode c;
				c.id = pComp->Attribute("id") ? pComp->Attribute("id") : "";
				c.name = pComp->Attribute("name") ? pComp->Attribute("name") : "";
				c.state = pComp->Attribute("state") ? pComp->Attribute("state") : "";
				c.numBonds = pComp->Attribute("numberOfBonds") ? pComp->Attribute("numberOfBonds") : "?";
				int cIdx = static_cast<int>(node.comps.size());
				if (!c.id.empty()) compById[c.id] = std::make_pair(mIdx, cIdx);
				node.comps.push_back(std::move(c));
			}
		}
		mols.push_back(std::move(node));
	}
	const int nMols = static_cast<int>(mols.size());
	if (nMols == 0) {
		if (rootStabilizerOut != nullptr) *rootStabilizerOut = 1;
		return 1;
	}

	vector<vector<vector<pair<int, int>>>> adj(nMols);
	for (int i = 0; i < nMols; ++i) adj[i].resize(mols[i].comps.size());
	if (pListOfBonds) {
		for (TiXmlElement *pBond = pListOfBonds->FirstChildElement("Bond");
				pBond != 0; pBond = pBond->NextSiblingElement("Bond")) {
			const char *s1 = pBond->Attribute("site1");
			const char *s2 = pBond->Attribute("site2");
			if (!s1 || !s2) continue;
			auto it1 = compById.find(s1);
			auto it2 = compById.find(s2);
			if (it1 == compById.end() || it2 == compById.end()) continue;
			adj[it1->second.first][it1->second.second].push_back(it2->second);
			adj[it2->second.first][it2->second.second].push_back(it1->second);
		}
	}

	vector<int> molMap(nMols, -1);
	vector<bool> molUsed(nMols, false);
	vector<vector<int>> compMap(nMols);
	vector<vector<bool>> compUsed(nMols);
	for (int i = 0; i < nMols; ++i) {
		compMap[i].assign(mols[i].comps.size(), -1);
		compUsed[i].assign(mols[i].comps.size(), false);
	}

	int count = 0;
	int rootStabCount = 0;
	std::function<void(int, int)> dfsComp;
	std::function<void(int)> dfsMol;

	dfsComp = [&](int mIdx, int cIdx) {
		if (cIdx == static_cast<int>(mols[mIdx].comps.size())) {
			dfsMol(mIdx + 1);
			return;
		}
		const int targetMol = molMap[mIdx];
		const auto &srcC = mols[mIdx].comps[cIdx];
		const auto &srcAdj = adj[mIdx][cIdx];
		for (int tc = 0; tc < static_cast<int>(mols[targetMol].comps.size()); ++tc) {
			if (compUsed[targetMol][tc]) continue;
			const auto &dstC = mols[targetMol].comps[tc];
			if (srcC.name != dstC.name || srcC.state != dstC.state || srcC.numBonds != dstC.numBonds) continue;
			const auto &dstAdj = adj[targetMol][tc];
			if (srcAdj.size() != dstAdj.size()) continue;
			bool bondsOk = true;
			for (const auto &nb : srcAdj) {
				if (nb.first < mIdx || (nb.first == mIdx && nb.second < cIdx)) {
					pair<int, int> mappedNb(molMap[nb.first], compMap[nb.first][nb.second]);
					if (std::find(dstAdj.begin(), dstAdj.end(), mappedNb) == dstAdj.end()) {
						bondsOk = false;
						break;
					}
				}
			}
			if (!bondsOk) continue;
			compMap[mIdx][cIdx] = tc;
			compUsed[targetMol][tc] = true;
			dfsComp(mIdx, cIdx + 1);
			compUsed[targetMol][tc] = false;
			compMap[mIdx][cIdx] = -1;
		}
	};

	dfsMol = [&](int mIdx) {
		if (mIdx == nMols) {
			++count;
			if (molMap[0] == 0) ++rootStabCount;
			return;
		}
		const auto &srcM = mols[mIdx];
		for (int tm = 0; tm < nMols; ++tm) {
			if (molUsed[tm]) continue;
			const auto &dstM = mols[tm];
			if (srcM.name != dstM.name || srcM.compartment != dstM.compartment ||
			    srcM.label != dstM.label || srcM.comps.size() != dstM.comps.size()) {
				continue;
			}
			molMap[mIdx] = tm;
			molUsed[tm] = true;
			dfsComp(mIdx, 0);
			molUsed[tm] = false;
			molMap[mIdx] = -1;
		}
	};

	dfsMol(0);
	if (rootStabilizerOut != nullptr) {
		*rootStabilizerOut = rootStabCount > 0 ? rootStabCount : 1;
	}
	return count > 0 ? count : 1;
}
} // namespace

bool NFinput::readObservableForTemplateMolecules(TiXmlElement *pObs,
		string observableName,
		vector <TemplateMolecule *> &tmList,
		vector <string> &stochRelation,
		vector <int> &stochQuantity,
		vector <bool> &matchOnce,
		System *s,
		map <string,double> &parameter,
		map<string,int> &allowedStates,
		int obsType,
		bool verbose,
		int &suggestedTraversalLimit,
		vector <int> *termGroupIds,
		vector <int> *templateAutomorphisms,
		vector <Compartment *> *termSpeciesCompartments,
		vector <int> *templateRootStabilizerAuts) {


	TiXmlElement *pListOfPatterns = pObs->FirstChildElement("ListOfPatterns");
	if(!pListOfPatterns) {
		cout<<"\n\n!! Warning:: Observable "<<observableName<<" contains no patterns!"<<endl;
		return true;
	}


	map <string, TemplateMolecule *> templates;

	//Read the pattern for symmetry
	TiXmlElement *pPattern;
	int patternIdx = 0;
	for ( pPattern = pListOfPatterns->FirstChildElement("Pattern"); pPattern != 0; pPattern = pPattern->NextSiblingElement("Pattern"), ++patternIdx)
	{
		const char *patternName = pPattern->Attribute("id");
		if(!patternName) {
			cerr<<"Pattern tag in observable "<<observableName<<" without a valid 'id' attribute.  Quiting"<<endl;
			return false;
		}

		string relation = "";
		int quantity = -1;

		if(pPattern->Attribute("relation")) {
			if(pPattern->Attribute("quantity")) {
				relation = pPattern->Attribute("relation");
				try {
				quantity = NFutil::convertToInt(pPattern->Attribute("quantity"));
				} catch (std::runtime_error e) {
					cerr<<"I couldn't parse the 'quantity' value when creating pattern: "<<patternName<<endl;
					cerr<<e.what()<<endl;
					return false;
				}
			} else {
				cerr<<"Error when creating observable: "<<observableName<<": relation attribute for stoichiometric\n";
				cerr<<"observable was found without a matching quantity attribute."<<endl;
				return false;
			}
		}

		//cout<<"   --- reading pattern "<<patternName<<" for symmetry"<<endl;
		// Species-level Pattern/@compartment (e.g. `@EC:A()`): enforce complex-level
		// species compartment matching on the observable, and for 3D compartments
		// molecules lacking Molecule/@compartment also inherit this default.
		Compartment *observablePatternCompartment = NULL;
		if (!NFinput::resolvePatternDefaultCompartment(pPattern, s, string(patternName), "Pattern", observablePatternCompartment)) return false;
		Compartment *observableDefaultMolCompartment =
			(observablePatternCompartment != nullptr && observablePatternCompartment->getSpatialDimensions() == 2)
			? nullptr
			: observablePatternCompartment;
		// A {MatchOnce} pattern counts a complex once, however many ways it
		// matches there (issue #163).
		bool patternMatchOnce = patternIsMatchOnce(pPattern);
		TiXmlElement *pListOfMols = pPattern->FirstChildElement("ListOfMolecules");
		Compartment *effectiveSpeciesCompartment = observablePatternCompartment;
		if (effectiveSpeciesCompartment != nullptr &&
		    effectiveSpeciesCompartment->getSpatialDimensions() != 2 &&
		    pListOfMols != nullptr) {
			for (TiXmlElement *pMol = pListOfMols->FirstChildElement("Molecule");
			     pMol != nullptr;
			     pMol = pMol->NextSiblingElement("Molecule")) {
				const char *molCompAttr = pMol->Attribute("compartment");
				if (molCompAttr != nullptr && *molCompAttr != '\0' &&
				    string(molCompAttr) != effectiveSpeciesCompartment->getId()) {
					effectiveSpeciesCompartment = nullptr;
					break;
				}
			}
		}
		if(pListOfMols) {
			int patternAut = 1;
			int patternRootStabAut = 1;
			if (const char *autAttr = pPattern->Attribute("automorphisms")) {
				try {
					patternAut = NFutil::convertToInt(autAttr);
				} catch (const std::runtime_error &e) {
					cerr << "I couldn't parse the 'automorphisms' value when creating pattern: " << patternName << endl;
					cerr << e.what() << endl;
					return false;
				}
				if (patternAut <= 0) {
					cerr << "Invalid 'automorphisms' value (" << patternAut << ") for observable pattern: " << patternName << endl;
					return false;
				}
				if (obsType == Observable::MOLECULES) {
					computeXmlPatternAutomorphisms(pListOfMols, pPattern->FirstChildElement("ListOfBonds"), &patternRootStabAut);
				}
			} else if (obsType == Observable::MOLECULES) {
				patternAut = computeXmlPatternAutomorphisms(pListOfMols, pPattern->FirstChildElement("ListOfBonds"), &patternRootStabAut);
			}

			// Expand equivalent-site permutations for Molecules observables (when not
			// {MatchOnce}) and for quantified Species observables so all symmetric
			// embeddings are counted.
			if((obsType==Observable::MOLECULES && !patternMatchOnce) || (obsType==Observable::SPECIES && !relation.empty()))
			{
				map <string, component> comps;
				map <string, component> symComps;
				map <string, component> symMap;

				//First, read the pattern for symmetry - if symmetries exist
				if(!readPatternForSymmetry(pListOfMols, s, patternName, comps, symComps, verbose)) return false;

				//Get the permutations that were created from the symmetries
				vector <map<string,component> > permutations;
				if(!generateRxnPermutations(permutations,symComps,symComps,verbose)) return false;

				//For each valid permutation, create a template molecule that can match it
				unsigned int n_permutations = permutations.size();
				for( unsigned int p=0; p<n_permutations; p++)
				{
					map <string,component> symMap = permutations.at(p);
					map <string,TemplateMolecule *> allTemplatesMap;
					TemplateMolecule *tm = readPattern(pListOfMols, s, parameter, allowedStates, patternName, allTemplatesMap, comps, symMap, verbose, suggestedTraversalLimit, observableDefaultMolCompartment);
					if(tm==NULL) return false;
					tmList.push_back(tm);

					stochRelation.push_back(relation);
					stochQuantity.push_back(quantity);
					if (termGroupIds != nullptr) termGroupIds->push_back(patternIdx);
					if (templateAutomorphisms != nullptr) templateAutomorphisms->push_back(patternAut);
					if (templateRootStabilizerAuts != nullptr) templateRootStabilizerAuts->push_back(patternRootStabAut);
					if (termSpeciesCompartments != nullptr) termSpeciesCompartments->push_back(effectiveSpeciesCompartment);
					matchOnce.push_back(false);
					if(verbose && !relation.empty()) {
						cout<<"\t\t\t\t\tHas stoichiometric constraint: '"<<relation<<" "<<quantity<<"'"<<endl;
					}
				}
			}

			//Otherwise, we only have to match once, so we do this for species
			//and for a {MatchOnce} Molecules pattern
			else if(obsType==Observable::SPECIES || obsType==Observable::MOLECULES) {

				map <string,TemplateMolecule *> allTemplatesMap;
				map <string, component> comps;
				map <string, component> symMap;

				TemplateMolecule *tm = readPattern(pListOfMols, s, parameter, allowedStates, patternName, allTemplatesMap, comps, symMap, verbose, suggestedTraversalLimit, observableDefaultMolCompartment);
				if(tm==NULL) return false;
				tmList.push_back(tm);
				stochRelation.push_back(relation);
				stochQuantity.push_back(quantity);
				if (termGroupIds != nullptr) termGroupIds->push_back(patternIdx);
				if (templateAutomorphisms != nullptr) templateAutomorphisms->push_back(patternAut);
				if (templateRootStabilizerAuts != nullptr) templateRootStabilizerAuts->push_back(patternRootStabAut);
				if (termSpeciesCompartments != nullptr) termSpeciesCompartments->push_back(effectiveSpeciesCompartment);
				matchOnce.push_back(patternMatchOnce);
				if(verbose && !relation.empty()) {
					cout<<"\t\t\t\t\tHas stoichiometric constraint: '"<<relation<<" "<<quantity<<"'"<<endl;
				}
			}

			//if the observable was not a valid type, we don't read anything
			else {}

		}
		else {
			cerr<<"Observable pattern in observable "<<observableName<<" without a valid 'ListOfMolecules'!  Quiting."<<endl;
			return false;
		}
	}


	return true;
}


bool NFinput::initObservables(
		TiXmlElement * pListOfObservables,
		System * s,
		map <string,double> &parameter,
		map<string,int> &allowedStates,
		bool verbose,
		int &suggestedTraversalLimit)
{
	try {
		//We will parse this in a similar manner to parsing species, except to say that we don't create
		//actual molecules, just template molecules.

		//First, we loop over all instances of the <Observable> tag
		TiXmlElement *pObs;
		for ( pObs = pListOfObservables->FirstChildElement("Observable"); pObs != 0; pObs = pObs->NextSiblingElement("Observable"))
		{

			string observableId="", observableName="", observableType="";

			//First get the observable name, id, and type
			if(!pObs->Attribute("id") || !pObs->Attribute("name") || !pObs->Attribute("type")) {
				cerr<<"Observable tag without a valid 'id' attribute.  Quiting"<<endl;
				return false;
			} else {
				observableId = pObs->Attribute("id");
				observableName = pObs->Attribute("name");
				observableType = pObs->Attribute("type");
			}
			if(verbose) cout<<"\t\tCreating Observable: '"<<observableName<<"' of type: '"<<observableType<<"'"<<endl;

			bool countUnique = false;
			if (const char *cuAttr = pObs->Attribute("countUnique")) {
				string cuStr(cuAttr);
				NFutil::trim(cuStr);
				countUnique = (cuStr == "1" || cuStr == "true" || cuStr == "True");
			}

			//Depending on the type of observable, we have to create it in a particular way
			NFutil::trim(observableType);
			if(observableType.compare("Molecules")==0)
			{
				//First, handle Molecules observables, which are counted for every instance
				//of the given pattern throughout the entire system (so when using identical component
				//names, a single molecule can match the pattern in potentially many ways.  This is
				//handled by cloning each of the ways that a molecule can match as a different template
				//molecule

				//First, read in the pattern as a list of template molecules, which creates the needed
				//symmetric templateMolecules as mentioned above
				vector <TemplateMolecule *> tmList;
				vector <string> stochRelation;
				vector <int> stochQuantity;
				vector <bool> matchOnce;
				vector <int> termGroupIds;
				vector <int> templateAutomorphisms;
				vector <int> templateRootStabilizerAuts;
				vector <Compartment *> termSpeciesCompartments;
				if(!readObservableForTemplateMolecules(pObs,observableName,tmList,stochRelation,stochQuantity,matchOnce,s,parameter,allowedStates,Observable::MOLECULES,verbose,suggestedTraversalLimit,&termGroupIds,&templateAutomorphisms,&termSpeciesCompartments,&templateRootStabilizerAuts)) {return false;}

				//Check if there are stoichiometric constraints
				bool hasStoichiometricConstraints = false;
				for (unsigned int i=0; i<stochRelation.size(); i++) {
					if (!stochRelation.at(i).empty()) {
						hasStoichiometricConstraints = true;
						break;
					}
				}

				//Create the observable, which in this case, is a MoleculesObservable
				MoleculesObservable *mo = nullptr;
				if (hasStoichiometricConstraints) {
					// auto-enable complex bookkeeping for stoichiometric Molecules observable
					if(!s->isUsingComplex()) {
						cout<<"Auto-enabling complex bookkeeping for Stoichiometric Molecules observable support."<<endl;
						s->setUsingComplex(true);
					}
					mo = new MoleculesObservable(observableName, tmList, stochRelation, stochQuantity);
				} else {
					mo = new MoleculesObservable(observableName, tmList);
				}
				mo->setMatchOnce(matchOnce);
				mo->setTermGroupIds(termGroupIds);
				mo->setTermSpeciesCompartments(termSpeciesCompartments);
				if (countUnique) {
					mo->setCountUnique(true);
					mo->setTemplateAutomorphisms(templateAutomorphisms);
					mo->setTemplateRootStabilizerAuts(templateRootStabilizerAuts);
				}

				//Add the observable to each molecule type that will have to check in with this observable
				//Generally, there is just one - but if there are multiple patterns, then we have to match
				//each one separately...
				if (mo->usesComplexTracking() || mo->countsPerComplex()) {
					if(!s->isUsingComplex()) {
						s->setUsingComplex(true);
					}
				} else {
					vector <MoleculeType *> addedMolTypes;
					for(unsigned int k=0; k<tmList.size(); k++) {
						bool alreadyAdded = false;
						for(unsigned int mtc=0; mtc<addedMolTypes.size(); mtc++) {
							if(addedMolTypes.at(mtc)==tmList.at(k)->getMoleculeType()) {
								alreadyAdded = true;
								break;
							}
						}
						if(alreadyAdded) continue;
						tmList.at(k)->getMoleculeType()->addMolObs(mo);
						addedMolTypes.push_back(tmList.at(k)->getMoleculeType());
					}
				}

				//Finally, add the observable to the system so that we can keep track of it for output
				s->addObservableForOutput(mo);

			}
			else if(observableType.compare("Species")==0) {

				cout<<"\nWarning!! Creating a Species Observable!  NFsim does not keep track of Species"<<endl;
				cout<<"by default, so this type of observable requires complex bookkeeping to be turned on"<<endl;
				cout<<"which makes NFsim run slower.  Be sure that you need this observable!\n"<<endl;

				if(!s->isUsingComplex()) {
					cout<<"Auto-enabling complex bookkeeping for Species observable support."<<endl;
					s->setUsingComplex(true);
				}

				//First, read in the pattern as a list of template molecules, which creates the needed
				//symmetric templateMolecules as mentioned above
				vector <TemplateMolecule *> tmList;
				vector <string> stochRelation;
				vector <int> stochQuantity;
				vector <bool> matchOnce;
				vector <int> termGroupIds;
				vector <Compartment *> termSpeciesCompartments;
				if(!readObservableForTemplateMolecules(pObs,observableName,tmList,stochRelation,stochQuantity,matchOnce,s,parameter,allowedStates,Observable::SPECIES,verbose, suggestedTraversalLimit, &termGroupIds, nullptr, &termSpeciesCompartments)) {return false;}

				SpeciesObservable *so = new SpeciesObservable(observableName,tmList,stochRelation,stochQuantity);
				so->setTermGroupIds(termGroupIds);
				so->setTermSpeciesCompartments(termSpeciesCompartments);
				if (countUnique) {
					so->setCountUnique(true);
				}
				s->addObservableForOutput(so);

			}
			else
			{
				cerr<<"Cannot create an Observable of type '"<<observableType<<"'."<<endl;
				cerr<<"The only valid types in NFsim are: 'Molecules' and 'Species', case sensitive."<<endl;
				return false;
			}

		}

		//Getting here means success!
		return true;

	} catch (...) {
		//oh no, what happened this time?
		return false;
	}

	return false;
}









namespace NFinput {
template <class Element>
TemplateMolecule *readPatternT(
		Element * pListOfMol,
		System * s,
		map <string,double>& /*parameter*/,
		map <string,int> &allowedStates,
		string patternName,
		map <string , TemplateMolecule *> &templates,
		map <string, component> &comps,
		map <string, component> &symMap,
		bool verbose,
		int &suggestedTraversalLimit,
		Compartment *defaultCompartment)
{
	try {

		//A vector to hold each template molecule as we compose the entire template molecule
		vector < TemplateMolecule * > tMolecules;

		//Maps that map binding site ids into a molecule location in the molecules vector
		//and the name of the binding site
		map <string, string> bSiteSiteMapping;
		map <string, int> bSiteMolMapping;

		//vectors that keep track of the states and thier specified values as we create the templates
		vector <string> stateName;
		vector <double> stateValue;

		vector <string> emptyBondSite;
		vector <string> occupiedBondSite;

		//An iterator
		vector <string>::iterator strVecIter;


		// Now loop through the molecules in the list
		Element *pMol;
		for ( pMol = pListOfMol->FirstChildElement("Molecule"); pMol != 0; pMol = pMol->NextSiblingElement("Molecule"))
		{
			//First get the type of molecule and retrieve the moleculeType object from the system
			string molName, molUid;
			if(!pMol->Attribute("name") || ! pMol->Attribute("id")) {
				cerr<<"!!!Error.  Invalid 'Molecule' tag found when creating pattern '"<<patternName<<"'. Quitting"<<endl;
				return NULL;
			} else {
				molName = pMol->Attribute("name");
				molUid = pMol->Attribute("id");
			}


			//Generate an error for any null or trash molecule
			if(molName=="Null" || molName=="NULL" || molName=="null") {
				cerr<<"\n\nError!  You cannot include a 'null' molecule in any reactant or observable pattern!"<<endl;
				cerr<<"Null is a keyword in NFsim used for degradation, so cannot be used.  Check your"<<endl;
				cerr<<"rules and patterns and remove any usage of 'Null' or 'null' or 'NULL'."<<endl;
				throw std::runtime_error("NFsim XML input error at line 5641");
			}
			if(molName=="Trash" || molName=="TRASH" || molName=="trash") {
				cerr<<"\n\nError!  You cannot include a 'trash' molecule in any reactant or observable pattern!"<<endl;
			    cerr<<"Trash is a keyword in NFsim used for degradation, so cannot be used.  Check your"<<endl;
			    cerr<<"rules and patterns and remove any usage of 'Trash' or 'trash' or 'TRASH'."<<endl;
				throw std::runtime_error("NFsim XML input error at line 5647");
			}


			//Get the moleculeType and create the actual template
			MoleculeType *moltype = s->getMoleculeTypeByName(molName);
			TemplateMolecule *tempmol = new TemplateMolecule(moltype);

			// Check for compartment constraint
			if (pMol->Attribute("compartment")) {
				string compartmentId = pMol->Attribute("compartment");
				Compartment * c = s->getCompartment(compartmentId);
				if (c) {
					tempmol->setCompartment(c);
				} else {
					cerr << "!!!Error. Pattern '" << patternName << "' refers to unknown compartment '" << compartmentId << "' in molecule '" << molUid << "'. Quitting" << endl;
					return NULL;
				}
			}
			if (defaultCompartment != NULL) {
				// Species-level Pattern/@compartment (e.g. `@PM:L().R()` or `@PM:L()`):
				// constrains the complex's species compartment rather than each
				// individual molecule's compartment (RuleWorld/nfsim#184).
				tempmol->setSpeciesCompartment(defaultCompartment);
				s->setHasSpeciesCompartmentPatterns(true);
			}
			if(verbose) cout<<"\t\t\t\tIncluding Molecule of type: "<<molName<<" with local id: " << molUid<<endl;

			//Create a comp element that matches onto this molecule so we can retrieve
			//any pointers to this molecule (for instance, to allow deletion of this molecule)
			component c(tempmol,"");
			comps.insert(pair <string, component> (molUid,c));


			//Loop through the components of the molecule in order to set state values
			Element *pListOfComp = pMol->FirstChildElement("ListOfComponents");
			if(pListOfComp)
			{
				Element *pComp;
				for ( pComp = pListOfComp->FirstChildElement("Component"); pComp != 0; pComp = pComp->NextSiblingElement("Component"))
				{
					//Get the basic components of this molecule
					string compId, compName, compBondCount;
					if(!pComp->Attribute("id") || !pComp->Attribute("name") || !pComp->Attribute("numberOfBonds")) {
						cerr<<"!!!Error.  Invalid 'Component' tag found when creating '"<<molUid<<"' of pattern '"<<patternName<<"'. Quitting"<<endl;
						return NULL;
					} else {
						compId = pComp->Attribute("id");
						compName = pComp->Attribute("name");
						compBondCount = pComp->Attribute("numberOfBonds");
					}

					//Set up basic component info so we can go back to it if need be...
					component c(tempmol,compName);
					comps.insert(pair <string, component> (compId,c));


					//////////////////////////////////////////////////////
					//////////////////////////////////////////////////////

					// For debugging: does this component actually exist?

//					cout<<"Here is the sym Map: "<<endl;
//					map <string,component>::iterator mapIter;
//					for(mapIter=symMap.begin();mapIter!=symMap.end(); mapIter++) {
//						cout<<mapIter->first<<"   "<<mapIter->second.name<<"  "<<mapIter->second.uniqueId<<endl;
//					}
//					component *symC;
//					cout<<compId<<endl;


					//////////////////////////////////////////////////////
					//////////////////////////////////////////////////////
					//////////////////////////////////////////////////////
					// Handle equivalent components off reaction center differently
					// it is off reaction center if 1) it is an eq component and 2) it is not in the symMap
					if(symMap.find(compId)==symMap.end() && moltype->isEquivalentComponent(compName)) {
						//cout<<"we should treat this as a symmetric constraint"<<endl;
						//cout<<"equivalent type! :"<<compName<<endl;
						int stateConstraint = -1;
						if(pComp->Attribute("state")) {
							string compStateValue = pComp->Attribute("state");
							if(compStateValue!="*" && compStateValue!="?") {
								if(allowedStates.find(molName+"_"+compName+"_"+compStateValue)==allowedStates.end()) {
									cerr<<"You are trying to give a pattern of type '"<<molName<<"', but you gave an "<<endl;
									cerr<<"invalid state! The state you gave was: '"<<compStateValue<<"'.  Quitting now."<<endl;
									return nullptr;
								} else {
									//State is a valid allowed state, so push it onto our list
									stateConstraint = allowedStates.find(molName+"_"+compName+"_"+compStateValue)->second;
								}
							}
						}

						//Check it as a binding site...
						int bondConstraint = TemplateMolecule::NO_CONSTRAINT;
						if(pComp->Attribute("numberOfBonds")) {
							string numOfBonds = pComp->Attribute("numberOfBonds");
							int numOfBondsInt = -1;

							//const int MUST_BE_OCCUPIED = -2;
							//const int EITHER_WAY_WORKS = -3;
							if(numOfBonds.compare("+")==0) {
								bondConstraint = TemplateMolecule::OCCUPIED;
							} else if(numOfBonds.compare("*")==0) {
								bondConstraint = TemplateMolecule::NO_CONSTRAINT;
							} else if(numOfBonds.compare("?")==0) {
								bondConstraint = TemplateMolecule::NO_CONSTRAINT;
							} else {
								try {
									numOfBondsInt = NFutil::convertToInt(numOfBonds);
								} catch (std::runtime_error e) {
									cerr<<"I couldn't parse the numberOfBonds value when creating pattern: "<<patternName<<endl;
									cerr<<e.what()<<endl;
									return nullptr;
								}

								if(numOfBondsInt==0) {
									bondConstraint = TemplateMolecule::EMPTY;
								} else if (numOfBondsInt==1) {
									bondConstraint = TemplateMolecule::OCCUPIED;
									bSiteSiteMapping[compId] = compName;
									bSiteMolMapping[compId] = tMolecules.size();
								} else {
									cerr<<"I can only handle a site that has 0 or 1 bonds in pattern: "<<patternName<<endl;
									cerr<<"You gave me "<<numOfBondsInt<<" instead for component "<<compName<<endl;
									return nullptr;
								}
							}
						}
						tempmol->addSymCompConstraint(compName,compId,bondConstraint,stateConstraint);


					//////////////////////////////////////////////////////
					//////////////////////////////////////////////////////
					//////////////////////////////////////////////////////
					} else {
						//cout<<"can be mapped as a symmetric component, or is not a symmetric component"<<endl;
						//Read in a state, if it is in fact has an associated state
						if(pComp->Attribute("state")) {
							string compStateValue = pComp->Attribute("state");

							//Make sure the given state is allowed (we allow for wildcards...)
							if(compStateValue!="*" && compStateValue!="?") {
								if(allowedStates.find(molName+"_"+compName+"_"+compStateValue)==allowedStates.end()) {
									cerr<<"You are trying to give a pattern of type '"<<molName<<"', but you gave an "<<endl;
									cerr<<"invalid state! The state you gave was: '"<<compStateValue<<"'.  Quitting now."<<endl;
									return nullptr;
								} else {
									//State is a valid allowed state, so push it onto our list
									int stateValueInt = allowedStates.find(molName+"_"+compName+"_"+compStateValue)->second;

									//Make sure we catch symmetric components in the case of a state change...
									component *symC;  //cout<<"state value: "<< compId;
									if(!lookup(symC, compId, comps, symMap)) {
										cerr<<"Could not find the symmetric component when creating a component state, but there\n";
										cerr<<"should have been one!!  I don't know what to do, so I'll quit."<<endl;
										return nullptr;
									}
									stateName.push_back(symC->symPermutationName);
									stateValue.push_back(stateValueInt);
								}
							}
						}

						//Check it as a binding site...
						if(pComp->Attribute("numberOfBonds")) {
							string numOfBonds = pComp->Attribute("numberOfBonds");
							int numOfBondsInt = -1;

							//Only try to parse this bond as a number if the number
							//of bonds is not the '+' character.  The '+' character implies
							//that the site is occupied without explicitly specifying who it is
							//bound to.  Now also handles the wild card character (implying that
							//it can be bound or unbound - it doesn't matter.
							const int MUST_BE_OCCUPIED = -2;
							const int EITHER_WAY_WORKS = -3;
							if(numOfBonds.compare("+")==0) {
								numOfBondsInt = MUST_BE_OCCUPIED;
							} else if(numOfBonds.compare("*")==0) {
								numOfBondsInt = EITHER_WAY_WORKS;
							} else if(numOfBonds.compare("?")==0) {
								numOfBondsInt = EITHER_WAY_WORKS;
							} else {
								try {
									numOfBondsInt = NFutil::convertToInt(numOfBonds);
								} catch (std::runtime_error e) {
									cerr<<"I couldn't parse the numberOfBonds value when creating pattern: "<<patternName<<endl;
									cerr<<e.what()<<endl;
									return nullptr;
								}
							}

							//cout<<"bond value: "<< compId <<"    -  " <<numOfBondsInt<<"\n";

							//Look up this site in case we have some symmetry going on...
							component *symC;
							if(!lookup(symC, compId, comps, symMap)) {
								cerr<<"Could not find the symmetric component when creating a binding site, but there\n";
								cerr<<"should have been one!!  I don't know what to do, so I'll quit."<<endl;
								return nullptr;
							}

							if(numOfBondsInt==MUST_BE_OCCUPIED) {
								occupiedBondSite.push_back(symC->symPermutationName);
							} else if(numOfBondsInt==EITHER_WAY_WORKS) {
								//add nothing if either way works of course!  There
								//is no constraint (the two ways are either bonded or not bonded)
							} else if(numOfBondsInt==0) {
								emptyBondSite.push_back(symC->symPermutationName);
							} else if (numOfBondsInt==1) {
								bSiteSiteMapping[compId] = symC->symPermutationName;
								bSiteMolMapping[compId] = tMolecules.size();
							} else {
								cerr<<"I can only handle a site that has 0 or 1 bonds in pattern: "<<patternName<<endl;
								cerr<<"You gave me "<<numOfBondsInt<<" instead for component "<<compName<<endl;
								return nullptr;
							}
						}

					} // end if statement over symmetric components
					//////////////////////////////////////////////////////
					//////////////////////////////////////////////////////
					//////////////////////////////////////////////////////

				} //end loop over components
			} //end if statement for compenents to exist


			//Loop through the states and set the constraints we need to set
			int k=0;
			for(strVecIter = stateName.begin(); strVecIter != stateName.end(); k++, strVecIter++ )
			{
				tempmol->addComponentConstraint(*strVecIter,(int)stateValue.at(k));
			}
			for(strVecIter = emptyBondSite.begin(); strVecIter != emptyBondSite.end(); strVecIter++ )
			{
				tempmol->addEmptyComponent(*strVecIter);
			}
			for(strVecIter = occupiedBondSite.begin(); strVecIter != occupiedBondSite.end(); strVecIter++ )
			{
				tempmol->addBoundComponent(*strVecIter);
			}



			//tempmol->printDetails();


			//Update our data storage with the new template and empty out the things we don't need
			templates.insert(pair <string, TemplateMolecule *> (molUid,tempmol));
			tMolecules.push_back(tempmol);
			stateName.clear();
			stateValue.clear();
			emptyBondSite.clear();
			occupiedBondSite.clear();
		}

		//Here is where we add the bonds to the template molecules in the pattern
		Element *pListOfBonds = pListOfMol->NextSiblingElement("ListOfBonds");
		if(pListOfBonds)
		{
			//First get the information on the bonds in the complex
			Element *pBond;
			for ( pBond = pListOfBonds->FirstChildElement("Bond"); pBond != 0; pBond = pBond->NextSiblingElement("Bond"))
			{
				//First, grab the bond information that we need to set things up
				string bondId, bSite1, bSite2;
				if(!pBond->Attribute("id") || !pBond->Attribute("site1") || !pBond->Attribute("site2")) {
					cerr<<"!! Invalid Bond tag for pattern: "<<patternName<<".  Quitting."<<endl;
					return nullptr;
				} else {
					bondId = pBond->Attribute("id");
					bSite1 = pBond->Attribute("site1");
					bSite2 = pBond->Attribute("site2");
				}

				//if(verbose)cout<<"reading bond "<<bondId<<" which connects "<<bSite1<<" to " <<bSite2<<endl;

				//Get the information on this bond that tells us which molecules to connect
				try {

//					cout<<"here"<<endl;
//					cout<<"bSite1: "<<bSite1<<endl;
//					cout<<"bSite2: "<<bSite2<<endl;
//
//					cout<<"bSiteSiteMapping"<<endl;
//					for ( std::map< string, string>::const_iterator iter = bSiteSiteMapping.begin();
//					iter != bSiteSiteMapping.end(); ++iter )
//						cout << iter->first << '\t' << iter->second << '\n';
//					cout<<"bSiteMolMapping"<<endl;
//					for ( std::map< string, string>::const_iterator iter = bSiteSiteMapping.begin();
//					iter != bSiteSiteMapping.end(); ++iter )
//						cout << iter->first << '\t' << iter->second << '\n';



					//First look up the info from the component maps
					auto it_site1 = bSiteSiteMapping.find(bSite1);
					auto it_site1_mol = bSiteMolMapping.find(bSite1);
					auto it_site2 = bSiteSiteMapping.find(bSite2);
					auto it_site2_mol = bSiteMolMapping.find(bSite2);
					if(		it_site1!=bSiteSiteMapping.end() &&
							it_site1_mol!=bSiteMolMapping.end() &&
							it_site2!=bSiteSiteMapping.end() &&
							it_site2_mol!=bSiteMolMapping.end()
							) {

						string bSiteName1 = it_site1->second;
						int bSiteMolIndex1 = it_site1_mol->second;
						string bSiteName2 = it_site2->second;
						int bSiteMolIndex2 = it_site2_mol->second;
						TemplateMolecule::bind(tMolecules.at(bSiteMolIndex1),bSiteName1.c_str(),bSite1,
								tMolecules.at(bSiteMolIndex2),bSiteName2.c_str(),bSite2);

						//Erase the bonds to make sure we don't add them again
						bSiteSiteMapping.erase(it_site1);
						bSiteMolMapping.erase(it_site1_mol);
						bSiteSiteMapping.erase(it_site2);
						bSiteMolMapping.erase(it_site2_mol);
					} else {

						cerr<<"here"<<endl;
						cerr<<"!!!!Invalid site value for bond: '"<<bondId<<"' when creating pattern '"<<patternName<<"'. "<<endl;
						cerr<<"This may be caused because you are adding two bonds to one binding site or because you listed"<<endl;
						cerr<<"a binding site at the end of the pattern that does not exist.  Quitting"<<endl;
						return nullptr;
					}
				} catch (exception& e) {

					cerr<<e.what()<<endl;

					cerr<<"now here"<<endl;

					cerr<<"!!!!Invalid site value for bond: '"<<bondId<<"' when creating pattern '"<<patternName<<"'. "<<endl;
					cerr<<"This may be caused because you are adding two bonds to one binding site or because you listed"<<endl;
					cerr<<"a binding site at the end of the pattern that does not exist.  Quitting"<<endl;
					return nullptr;
				}
			}
		}

		//Now, we have to loop through all the bonds that we did not explicitly use, but that we set to bonded
		//this must be a constraint on our pattern.
		try {
			map<string,string>::iterator strMapit;
			for(strMapit = bSiteSiteMapping.begin(); strMapit != bSiteSiteMapping.end(); strMapit++ ) {
				string bSiteId = (*strMapit).first;
				string bSiteName = (*strMapit).second;
				int bSiteMolIndex = bSiteMolMapping.find(bSiteId)->second;

				//skip symmetric sites here, because we already considered them earlier...
				if(tMolecules.at(bSiteMolIndex)->getMoleculeType()->isEquivalentComponent(bSiteName.c_str())) {
					continue;
				}

				tMolecules.at(bSiteMolIndex)->addBoundComponent(bSiteName);
			}
		} catch (exception& e) {
			cerr<<"Something went wacky when I was parsing pattern '"<<patternName<<"'."<<endl;
			cerr<<"It happened as I was trying to add an occupied binding site to a template molecule."<<endl;
			return nullptr;
		}


		//Print out all the templates we made...
		//for(int k=0; k<tMolecules.size(); k++) {
		//	tMolecules.at(k)->printDetails(cout);
		//}


		//Now we have to find disjointed sets - that is whenever we have a Template
		//Molecule that is connected, but not explicitly through bonds, we have to
		//connect them via the connectedTo specification


		//cout<<"checking for disjoint sets..."<<endl;
		vector <vector <TemplateMolecule *> > sets;
		vector <int> uniqueSetId;
		int setCount = TemplateMolecule::getNumDisjointSets(tMolecules,sets,uniqueSetId);

//		cout<<"Unique Set Ids for the templates: "<<endl;
//		for(unsigned int i=0; i<uniqueSetId.size(); i++) {
//			cout<<uniqueSetId.at(i)<<endl;
//		}


		if(setCount>1) {
			// Auto-enable complex bookkeeping for disjoint patterns
			if(!s->isUsingComplex()) {
				cout<<"Auto-enabling complex bookkeeping for disjoint pattern support."<<endl;
				s->setUsingComplex(true);
			}

			cout<<"\nFound disjoint sets in a pattern. (As in A().B(), with no explicit connection through components)\n";
			cout<<"Warning!  These type of patterns can be dangerous!!  They also make NFsim run slower!\n";
			cout<<"If you can express this pattern without this syntax, it is highly advised!\n"<<endl;

			//Add the connected-to connections
			int tm1=0; int tm2=0;

			//connect them in order, 0 to 1, then 1 to 2, then 2 to 3...
			for(int cSet=0; cSet<(setCount-1); cSet++) {

				//cout<<"Matching up set: "<<cSet<<" to "<<cSet+1<<endl;
				for(unsigned int i=0; i<tMolecules.size(); i++) {
					if(uniqueSetId.at(i)==cSet) { tm1=i; break; }
				}
				for(unsigned int i=0; i<tMolecules.size(); i++) {
					if(uniqueSetId.at(i)==(cSet+1)) { tm2=i; break; }
				}
				int ctIndex1=tMolecules.at(tm1)->getN_connectedTo();
				int ctIndex2=tMolecules.at(tm2)->getN_connectedTo();
				tMolecules.at(tm1)->addConnectedTo(tMolecules.at(tm2),ctIndex2);
				tMolecules.at(tm2)->addConnectedTo(tMolecules.at(tm1),ctIndex1);
			}


			//for(unsigned int i=0; i<tMolecules.size(); i++) {
			//	tMolecules.at(i).addConnectedTo(tMolecules.at())
			//	tMolecules.at(i)->printDetails();
			//}

			//cout<<"traversing...  let's see if we got everyone:"<<endl;
			//vector <TemplateMolecule *> tmList;
			//TemplateMolecule::traverse(tMolecules.at(1),tmList);
			//for(unsigned int i=0; i<tmList.size(); i++) {
			//	tmList.at(i)->printDetails();
			//}


		}


		//The number of templateMolecules in this pattern will give us the depth of the traversal that we could
		//ever really encounter in the system, so we should suggest that this be the traversal limit if it
		//is higher than what has already been suggested.
		// +1 accounts for cases where a reaction creates/destroys a bond, requiring one extra hop.
		if((int)tMolecules.size() + 1 > suggestedTraversalLimit) {
			suggestedTraversalLimit = (int)tMolecules.size() + 1;
		}

		//Grab the first template molecule from the list, and arbitrarily set this as the root
		if(tMolecules.empty()){
			cerr<<"You have a pattern named "<<patternName<<" that doesn't include any actual patterns!  (Or I just couldn't find any)"<<endl;
			cerr<<"Therefore, I see no other choice than to quit until you fix the problem."<<endl;
			return nullptr;
		}
		TemplateMolecule *finalTemplate = tMolecules.at(0);

		tMolecules.clear();
		bSiteMolMapping.clear();
		bSiteSiteMapping.clear();


		//Add a pointer to this reactant as a component so that we can get to it on deletes
		component c(finalTemplate, "");
		comps.insert(pair <string, component> (patternName,c));


		if(verbose) { cout<<"\t\t\t\t => Final processed pattern: "<<finalTemplate->getPatternString()<<endl; }
		return finalTemplate;
	} catch (...) {
		//Here's our final catch all!
		return nullptr;
	}

	return nullptr;
}


}

TemplateMolecule *NFinput::readPattern(
		TiXmlElement * pListOfMol,
		System * s,
		map <string,double> &parameter,
		map <string,int> &allowedStates,
		string patternName,
		map <string , TemplateMolecule *> &templates,
		map <string, component> &comps,
		map <string, component> &symMap,
		bool verbose,
		int &suggestedTraversalLimit,
		Compartment *defaultCompartment)
{
	return readPatternT<TiXmlElement>(pListOfMol, s, parameter, allowedStates, patternName, templates, comps, symMap, verbose, suggestedTraversalLimit, defaultCompartment);
}

bool NFinput::readProductPattern(
		TiXmlElement * pListOfMol,
		System * s, map <string,double>& /*parameter*/,
		map<string,int> &allowedStates,
		string patternName,
		vector <MoleculeType *> &productMoleculeTypes,
		vector < vector <int> > &stateInformation,
		vector < vector <int> > &bindingSiteInformation,
		bool verbose,
		Compartment *defaultCompartment)
{
	try {

		// This legacy overload records only molecule types, so compartment
		// constraints are unrepresentable here: fail closed rather than
		// silently dropping a species-level Pattern/@compartment.
		if (defaultCompartment != NULL) {
			cerr << "!!!Error. Product pattern '" << patternName << "' carries a species-level compartment that readProductPattern cannot represent. Quitting" << endl;
			return false;
		}

		//Variables to remember the index of things
		const int proMolTypeIndex = 0;
		const int stateIndex = 1, stateValue=2;
		const int bSiteIndex = 1, partnerMolTypeIndex = 2, partnerBsiteIndex = 3;

		//First, set up the stateInformation vector
		{
			//v1 maps index into productMoleculetypes, v2 maps the stateIndex
			//v3 maps the state value
			vector <int> v1,v2,v3;
			stateInformation.push_back(v1);
			stateInformation.push_back(v2);
			stateInformation.push_back(v3);
		}

		//And here we go with the bindingSiteInformation vector
		{
			//v1 maps index into productMoleculetypes, v2 maps the bindingSiteIndex
			//v3 maps the partner's index into productMoleculeTypes, and v4 maps the
			vector <int> v1,v2,v3, v4;
			bindingSiteInformation.push_back(v1);
			bindingSiteInformation.push_back(v2);
			bindingSiteInformation.push_back(v3);
			bindingSiteInformation.push_back(v4);
		}

		//Some mappings to keep track of binding sites
		map <string, string> bSiteSiteMapping;
		map <string, int> bSiteMolMapping;

		//Map the ids of the molecules with thier location in the productMoleculeTypes vector
		map <string,int> uniqueIdMapping;

		// Now loop through the molecules in the list
		TiXmlElement *pMol;
		bool foundTrash = false;
		for ( pMol = pListOfMol->FirstChildElement("Molecule"); pMol != 0; pMol = pMol->NextSiblingElement("Molecule"))
		{
			//First get the type of molecule and retrieve the moleculeType object from the system
			string molName, molUid;
			if(!pMol->Attribute("name") || ! pMol->Attribute("id")) {
				cerr<<"!!!Error.  Invalid 'Molecule' tag found when creating product pattern '"<<patternName<<"'. Quitting"<<endl;
				return false;
			} else {
				molName = pMol->Attribute("name");
				molUid = pMol->Attribute("id");
			}

			//Skip anything that is a null molecule
			if(molName=="Null" || molName=="NULL" || molName=="null") {
				if(verbose) cout<<"\t\t\t\tskipping a null molecule in product pattern..."<<endl;
				foundTrash=true;
				continue;
			}
			//Skip anything that is trash molecule
			if(molName=="Trash" || molName=="TRASH" || molName=="trash") {
				if(verbose) cout<<"\t\t\t\tskipping a trash molecule in product pattern..."<<endl;
				foundTrash=true;
				continue;
			}

			// This legacy overload records only molecule types, so a per-molecule
			// compartment is unrepresentable here: fail closed rather than
			// silently ignoring it.
			if (pMol->Attribute("compartment")) {
				cerr << "!!!Error. Product pattern '" << patternName << "' molecule '" << molUid << "' carries a compartment that readProductPattern cannot represent. Quitting" << endl;
				return false;
			}

			//Retrieve the moleculeType and remember it
			MoleculeType *moltype = s->getMoleculeTypeByName(molName);
			productMoleculeTypes.push_back(moltype);

			int currentMoleculeTypeIndex = productMoleculeTypes.size()-1;
			uniqueIdMapping.insert(pair<string,int>(molUid,currentMoleculeTypeIndex));

			if(verbose) cout<<"\t\t\t\tIncluding Product Molecule of type: "<<molName<<" with local id: " << molUid<<endl;

			//Loop through the components of the molecule in order to remember state values
			TiXmlElement *pListOfComp = pMol->FirstChildElement("ListOfComponents");
			if(pListOfComp)
			{
				TiXmlElement *pComp;
				for ( pComp = pListOfComp->FirstChildElement("Component"); pComp != 0; pComp = pComp->NextSiblingElement("Component"))
				{
					//Get the basic components of this molecule
					string compId, compName, compBondCount;
					if(!pComp->Attribute("id") || !pComp->Attribute("name") || !pComp->Attribute("numberOfBonds")) {
						cerr<<"!!!Error.  Invalid 'Component' tag found when creating '"<<molUid<<"' of pattern '"<<patternName<<"'. Quitting"<<endl;
						return false;
					} else {
						compId = pComp->Attribute("id");
						compName = pComp->Attribute("name");
						compBondCount = pComp->Attribute("numberOfBonds");
					}


					//Read in a state, if it is in fact a state
					if(pComp->Attribute("state")) {
						string compStateValue = pComp->Attribute("state");

						//Make sure the given state is allowed
						if(isRelativeProductStateAnnotation(pComp, moltype)) {
							// The StateChange operation applies PLUS/MINUS.
						} else if(allowedStates.find(molName+"_"+compName+"_"+compStateValue)==allowedStates.end()) {
							cerr<<"You are trying to give a pattern of type '"<<molName<<"', but you gave an "<<endl;
							cerr<<"invalid state! The state you gave was: '"<<compStateValue<<"'.  Quitting now."<<endl;
							return false;
						} else {
							//State is a valid allowed state, so push it onto our lists to remember it
							int stateValueInt = allowedStates.find(molName+"_"+compName+"_"+compStateValue)->second;
							stateInformation.at(proMolTypeIndex).push_back(currentMoleculeTypeIndex);
							stateInformation.at(stateIndex).push_back(moltype->getCompIndexFromName(compName));
							stateInformation.at(stateValue).push_back(stateValueInt);
						}
					}

					//Otherwise, parse it as a binding site - here we just check to make sure the number of
					//bonds specified is 0 or 1, and remember the site if it was set to 1.  This way we ensure
					//that you can't specify the site has zero bonds, but later try to add a bond there.
					if(pComp->Attribute("numberOfBonds")) {
						string numOfBonds = pComp->Attribute("numberOfBonds");
						int numOfBondsInt = -1;
						//string bondConstraint;

						//const int MUST_BE_OCCUPIED = -2;
						//const int EITHER_WAY_WORKS = -3;
						if(numOfBonds.compare("+")==0) {
							//bondConstraint = TemplateMolecule::OCCUPIED;
							//numOfBondsInt=1;
						} else if(numOfBonds.compare("*")==0) {
							//bondConstraint = TemplateMolecule::NO_CONSTRAINT;
						} else if(numOfBonds.compare("?")==0) {
							//bondConstraint = TemplateMolecule::NO_CONSTRAINT;
						} else {
							try {
								numOfBondsInt = NFutil::convertToInt(numOfBonds);
							} catch (std::runtime_error e) {
								cerr<<"I couldn't parse the numberOfBonds value when creating pattern: "<<patternName<<endl;
								cerr<<e.what()<<endl;
								return false;
							}
							if (numOfBondsInt==1) {
								bSiteSiteMapping[compId] = compName;
								bSiteMolMapping[compId] = currentMoleculeTypeIndex;
							} else if (numOfBondsInt!=0) {
								cerr<<"I can only handle a site that has 0 or 1 bonds in pattern: "<<patternName<<endl;
								cerr<<"You gave me "<<numOfBondsInt<<" instead for component "<<compName<<endl;
								return false;
							}
						}


					}
				} //end loop over components
			} //end if statement for compenents to exist
		} // end loop over molecules



		//Here is where we find the bonds that need to be created
		TiXmlElement *pListOfBonds = pListOfMol->NextSiblingElement("ListOfBonds");
		if(pListOfBonds)
		{
			//First get the information on the bonds in the complex
			TiXmlElement *pBond;
			for ( pBond = pListOfBonds->FirstChildElement("Bond"); pBond != 0; pBond = pBond->NextSiblingElement("Bond"))
			{
				//First, grab the bond information that we need to set things up
				string bondId, bSite1, bSite2;
				if(!pBond->Attribute("id") || !pBond->Attribute("site1") || !pBond->Attribute("site2")) {
					cerr<<"!! Invalid Bond tag for pattern: "<<patternName<<".  Quitting."<<endl;
					return false;
				} else {
					bondId = pBond->Attribute("id");
					bSite1 = pBond->Attribute("site1");
					bSite2 = pBond->Attribute("site2");
				}

				//if(verbose)cout<<"reading bond "<<bondId<<" which connects "<<bSite1<<" to " <<bSite2<<endl;

				//Get the information on this bond that tells us which molecules to connect
				try {

					//First look up the info and add the bond
					auto it_site1 = bSiteSiteMapping.find(bSite1);
					auto it_site1_mol = bSiteMolMapping.find(bSite1);
					auto it_site2 = bSiteSiteMapping.find(bSite2);
					auto it_site2_mol = bSiteMolMapping.find(bSite2);
					string bSiteName1 = it_site1->second;
					int bSiteMolTypeIndex1 = it_site1_mol->second;
					string bSiteName2 = it_site2->second;
					int bSiteMolIndex2 = it_site2_mol->second;

					//Add the information to the list
					bindingSiteInformation.at(proMolTypeIndex).push_back(bSiteMolTypeIndex1);
					unsigned int bSiteIndex1 = productMoleculeTypes.at(bSiteMolTypeIndex1)->getCompIndexFromName(bSiteName1);
					bindingSiteInformation.at(bSiteIndex).push_back(bSiteIndex1);
					bindingSiteInformation.at(partnerMolTypeIndex).push_back(bSiteMolIndex2);
					unsigned int bSiteIndex2 = productMoleculeTypes.at(bSiteMolIndex2)->getCompIndexFromName(bSiteName2);
					bindingSiteInformation.at(partnerBsiteIndex).push_back(bSiteIndex2);

					//Erase the bonds to make sure we don't add them again
					bSiteSiteMapping.erase(it_site1);
					bSiteMolMapping.erase(it_site1_mol);
					bSiteSiteMapping.erase(it_site2);
					bSiteMolMapping.erase(it_site2_mol);
				} catch (exception& e) {
					cerr<<"here we are"<<endl;

					cerr<<"!!!!Invalid site value for bond: '"<<bondId<<"' when creating product pattern '"<<patternName<<"'. "<<endl;
					cerr<<"This may be caused because you are adding two bonds to one binding site or because you listed"<<endl;
					cerr<<"a binding site at the end of the pattern that does not exist.  Quitting"<<endl;
					return false;
				}
			}
		}


		//Make sure we actually did something!
		if(productMoleculeTypes.empty()){
			if(foundTrash) {
				if(verbose) cout<<"\t\t\t\tWarning: You have an add molecule rule, but only a Trash or Null pattern listed..."<<endl;
				return true;
			}
			cerr<<"You have a product pattern named "<<patternName<<" that doesn't include any actual patterns!  (Or I just couldn't find any)"<<endl;
			cerr<<"Therefore, I see no other choice than to quit until you fix the problem."<<endl;
			return false;
		}

		bSiteMolMapping.clear();
		bSiteSiteMapping.clear();
		return true;
	} catch (...) {
		//Here's our final catch all!
		return false;
	}

	return false;
}



namespace NFinput {
template <class Element>
bool readProductMoleculeT(
		Element * pMol,
		System * s,
		map <string,double>& /*parameter*/,
		map<string,int> & allowedStates,
		string patternName,
		vector <MoleculeCreator *> & moleculeCreatorsList,
		map <string, component> & comps,
		vector <Compartment *> & productCompartments,
		bool verbose,
		Compartment *defaultCompartment)
{
	try
	{
		// this will hold the template molecule
		TemplateMolecule * tempmol;
		// this holds a pointer to the molecule type
		MoleculeType     * moltype;
		// this will hold the state information
		vector < pair <int,int> >  component_states;


		//First get the type of molecule and retrieve the moleculeType object from the system
		string molName, molUid;

		if( !pMol->Attribute("name") || !pMol->Attribute("id") )
		{
			cerr << "!!!Error.  Invalid 'Molecule' tag found when creating product molecule '"
			     << patternName << "'. Quitting" << endl;
			return false;
		}

		molName = pMol->Attribute("name");
		molUid  = pMol->Attribute("id");


		//Skip anything that is a null molecule
		if(molName=="Null" || molName=="NULL" || molName=="null")
		{
			if(verbose) cout<<"\t\t\t\treadProductMolecule is ignoring " << molName << " molecule..."<<endl;
			return true;
		}

		//Skip anything that is trash molecule
		if(molName=="Trash" || molName=="TRASH" || molName=="trash")
		{
			if(verbose) cout<<"\t\t\t\treadProductMolecule is ignoring " << molName << " molecule..."<<endl;
			return true;
		}


		// Retrieve the moleculeType and remember it
		moltype = s->getMoleculeTypeByName( molName );

		// Create the TemplateMolecule
		tempmol = new TemplateMolecule( moltype );

		Compartment * comp = NULL;
		if (pMol->Attribute("compartment")) {
			string compartmentId = pMol->Attribute("compartment");
			comp = s->getCompartment(compartmentId);
			if (comp) {
				tempmol->setCompartment(comp);
				productCompartments.push_back(comp);
			} else {
				cerr << "!!!Error. Pattern '" << patternName << "' refers to unknown compartment '" << compartmentId << "' in product molecule '" << molUid << "'. Quitting" << endl;
				return false;
			}
		} else if (defaultCompartment != NULL) {
			// Species-level ProductPattern/@compartment (e.g. `@EC:A()`): an
			// explicit Molecule/@compartment keeps precedence (molecule wins,
			// as in the direct AST/compiled lowering); otherwise inherit the
			// default and record it for zero-order volume conversion.
			comp = defaultCompartment;
			tempmol->setCompartment(comp);
			productCompartments.push_back(comp);
		}

		// Create a component object for this molecule
		component c_mol(tempmol,"");
		comps.insert( pair <string, component> (molUid,c_mol) );


	    // Write some info if verbose
		if(verbose) cout << "\t\t\t\tIncluding Product Molecule of type: " << molName
		                 << " with local id: " << molUid << endl;


		// BEGIN building the symmetric component list that we need to consider
		// we have to remember the symmetric sites- the input file is going to provide us
		// with the generic site name, but to actually create the molecule, those site names
		// must be mapped onto a specific site name.  So here, we use the molecule type
		// to create us a vector of queues of names that, when given a generic site component, such
		// as 'r', will return us the next available specific site name, such as 'r3' (if we
		// have used up 'r1' and 'r2' already).  This also allows us to check at the end
		// if we used up all the sites, because if we didn't, then this new molecule has
		// not been completely specified.  --michael

		//step 1: generate the vector of queues.  The way this is set up is the vector is as
		//long as the number of equivalence classes (which is the number of unique site names)
		//and for each type of symmetric site, we list all the individual names of the specific
		//sites.
		int numberOfSymmetricSites = moltype->getNumOfEquivalencyClasses();
		vector < queue <string> > symmetricSitesNotUsed;
		for(int i=0; i<numberOfSymmetricSites; i++)
		{
			queue <string> q;
			symmetricSitesNotUsed.push_back(q);
		}




		//step 2: loop over the molecules components and populate the vector of queues
        for(int k=0; k<moltype->getNumOfComponents(); k++) {

        	string compName = moltype->getComponentName(k);

        	// if the component is symmetric...
        	if(moltype->isEquivalentComponent(k)) {

        		string genericCompName = moltype->getEquivalenceClassComponentNameFromComponentIndex(k);
        		//cout<<"generic compname: "<< genericCompName <<endl;

        		// then we determine the component equivalence class number and add it to the queue
        		int eqClassNumber = moltype->getEquivalenceClassNumber(k);
        		symmetricSitesNotUsed.at(eqClassNumber).push(compName);
        		//cout<<"eq class number: "<< moltype->getEquivalenceClassNumber(k) <<endl;
        	}
        }


		// END building the symmetric component list that we need to consider
        // /////////////////////////////////////////////////////////////////////////////


		//Loop through the components of the molecule in order to remember state values
		Element * pListOfComp = pMol->FirstChildElement("ListOfComponents");
		if(pListOfComp)
		{
			Element *pComp;
			for ( pComp = pListOfComp->FirstChildElement("Component");
					pComp != 0;  pComp = pComp->NextSiblingElement("Component") )
			{

				//Get the basic components of this molecule (ignore any bonds)
				string compId, compName, compStateValue;
				int componentIndex, stateValueIndex;

				if( !pComp->Attribute("id") || !pComp->Attribute("name") || !pComp->Attribute("numberOfBonds") )
				{
					cerr << "!!!Error.  Invalid 'Component' tag found when creating '" << molUid
					     << "' of pattern '"<< patternName << "'. Quitting." << endl;
					return false;
				}

				compId   = pComp->Attribute("id");
				compName = pComp->Attribute("name");

				// we need to make sure this isn't a symmetric component
				if(moltype->isEquivalentComponent(compName))
				{
					//cout<<"Is EQ component!"<<endl;
					int eqClass = moltype->getEquivalencyClassNumber(compName);
					//cout<<"class: "<<moltype->getEquivalencyClassNumber(compName)<<endl;
					if (symmetricSitesNotUsed.at(eqClass).size()>0) {
						compName = (symmetricSitesNotUsed.at(eqClass)).front();
						(symmetricSitesNotUsed.at(eqClass)).pop();
					} else {
						cerr <<"In readProductMoleculeT(...): some symmetric components were specified more times than they were originally declared!"<<endl;
						cerr <<"This must be an error in BioNetGen, as all molecules to be created must have all component sites specified!\n\n"<<endl;
						return false;
					}
				}

				// Add empty component site to the templateMolecule
				tempmol->addEmptyComponent( compName );

				// Construct a component object for ths site
				component c_site(tempmol,compName);
				comps.insert(pair <string, component> (compId,c_site));

				// Read in a state, if it is in fact a state
				if(pComp->Attribute("state"))
				{
					compStateValue = pComp->Attribute("state");

					//Make sure the given state is allowed
					if( isRelativeProductStateAnnotation(pComp, moltype) )
					{
						// The StateChange operation applies PLUS/MINUS.
						continue;
					}
					if( allowedStates.find(molName+"_"+compName+"_"+compStateValue)==allowedStates.end() )
					{
						cerr << "Attempt to assign invalid component state value '" << compStateValue
						     << "' in product molecule '" << molName << "'.  Quitting now." << endl;
						return false;
					}

					// State is a valid allowed state: get component index
					componentIndex  = moltype->getCompIndexFromName(compName);
					// Get state value index
					stateValueIndex = allowedStates.find(molName+"_"+compName+"_"+compStateValue)->second;
					// Push onto component states vector
					component_states.push_back( pair <int,int> (componentIndex, stateValueIndex) );

					// add component state value constraint to the template molecule
					tempmol->addComponentConstraint( compName, compStateValue );
				}

			} //end loop over components

		} //end if statement for compenents to exist


		// //// quick check to see if we used up all symmetric component sites
		for(unsigned int i=0; i<symmetricSitesNotUsed.size(); i++) {
			if(symmetricSitesNotUsed.at(i).size()>0) {
				cerr <<"In readProductMoleculeT(...): some symmetric components exist, but were not defined!"<<endl;
				cerr <<"This must be an error in BioNetGen, as all molecules to be created must have all component sites specified!\n\n"<<endl;
				return false;
			}
		}






		// don't forget:  add molecule creator to list
		moleculeCreatorsList.push_back( new MoleculeCreator( tempmol, moltype, component_states, comp ) );

		// return the templateMolecule
		return true;
	}
	catch (...)
	{
		//Here's our final catch all!
		return false;
	}


	return false;
}




}

bool NFinput::readProductMolecule(
		TiXmlElement * pMol,
		System * s,
		map <string,double> & parameter,
		map<string,int> & allowedStates,
		string patternName,
		vector <MoleculeCreator *> & moleculeCreatorsList,
		map <string, component> & comps,
		vector <Compartment *> & productCompartments,
		bool verbose,
		Compartment *defaultCompartment)
{
	return readProductMoleculeT<TiXmlElement>(pMol, s, parameter, allowedStates, patternName, moleculeCreatorsList, comps, productCompartments, verbose, defaultCompartment);
}

namespace NFinput {
template <class Element>
int readTemplatePatternT(
		Element * pListOfMol,
		System * s,
		map <string,int> &allowedStates,
		string patternName,
		map <string , TemplateMolecule *> &templates,
		map <string, component> &comps,
		map <string, component> &symMap,
		bool verbose,
		Compartment *defaultCompartment)
{
	try {

		//A vector to hold each template molecule as we compose the entire template molecule
		vector < TemplateMolecule * > tMolecules;

		//Maps that map binding site ids into a molecule location in the molecules vector
		//and the name of the binding site
		map <string, string> bSiteSiteMapping;
		map <string, int> bSiteMolMapping;

		//vectors that keep track of the states and thier specified values as we create the templates
		vector <string> stateName;
		vector <double> stateValue;

		vector <string> emptyBondSite;
		vector <string> occupiedBondSite;

		//An iterator
		vector <string>::iterator strVecIter;

		// Now loop through the molecules in the list
		Element *pMol;
		bool foundTrash = false;
		for ( pMol = pListOfMol->FirstChildElement("Molecule"); pMol != 0; pMol = pMol->NextSiblingElement("Molecule"))
		{
			//First get the type of molecule and retrieve the moleculeType object from the system
			string molName, molUid;
			if(!pMol->Attribute("name") || ! pMol->Attribute("id")) {
				cerr<<"!!!Error.  Invalid 'Molecule' tag found when creating pattern '"<<patternName<<"'. Quitting"<<endl;
				return 0;
			} else {
				molName = pMol->Attribute("name");
				molUid = pMol->Attribute("id");
			}

			//Generate an error for any null or trash molecule
			if(molName=="Null" || molName=="NULL" || molName=="null") {
				// cerr<<"\n\nError!  You cannot include a 'null' molecule in any reactant or observable pattern!"<<endl;
				// cerr<<"Null is a keyword in NFsim used for degradation, so cannot be used.  Check your"<<endl;
				// cerr<<"rules and patterns and remove any usage of 'Null' or 'null' or 'NULL'."<<endl;
				// exit(1);
				if(verbose) cout<<"\t\t\tSkipping a null molecule in species declaration"<<endl;
				foundTrash=true;
				continue;
			}
			if(molName=="Trash" || molName=="TRASH" || molName=="trash") {
				// cerr<<"\n\nError!  You cannot include a 'trash' molecule in any reactant or observable pattern!"<<endl;
			    // cerr<<"Trash is a keyword in NFsim used for degradation, so cannot be used.  Check your"<<endl;
			    // cerr<<"rules and patterns and remove any usage of 'Trash' or 'trash' or 'TRASH'."<<endl;
				// exit(1);
				if(verbose) cout<<"\t\t\t\tskipping a trash molecule in product pattern..."<<endl;
				foundTrash=true;
				continue;
			}

			//Get the moleculeType and create the actual template
			MoleculeType *moltype = s->getMoleculeTypeByName(molName);
			TemplateMolecule *tempmol = new TemplateMolecule(moltype);

			// Check for compartment constraint
			if (pMol->Attribute("compartment")) {
				string compartmentId = pMol->Attribute("compartment");
				Compartment * c = s->getCompartment(compartmentId);
				if (c) {
					tempmol->setCompartment(c);
				} else {
					cerr << "!!!Error. Pattern '" << patternName << "' refers to unknown compartment '" << compartmentId << "' in molecule '" << molUid << "'. Quitting" << endl;
					return 0;
				}
			} else if (defaultCompartment != NULL) {
				// Species-level Pattern/@compartment (e.g. `@EC:A()`): an explicit
				// Molecule/@compartment keeps precedence (molecule wins, as in the
				// direct AST/compiled lowering); otherwise inherit the default.
				tempmol->setCompartment(defaultCompartment);
			}
			if(verbose) cout<<"\t\t\t\tIncluding Molecule of type: "<<molName<<" with local id: " << molUid<<endl;

			//Create a comp element that matches onto this molecule so we can retrieve
			//any pointers to this molecule (for instance, to allow deletion of this molecule)
			component c(tempmol,"");
			comps.insert(pair <string, component> (molUid,c));

			//Loop through the components of the molecule in order to set state values
			Element *pListOfComp = pMol->FirstChildElement("ListOfComponents");
			if(pListOfComp)
			{
				Element *pComp;
				for ( pComp = pListOfComp->FirstChildElement("Component"); pComp != 0; pComp = pComp->NextSiblingElement("Component"))
				{
					//Get the basic components of this molecule
					string compId, compName, compBondCount;
					if(!pComp->Attribute("id") || !pComp->Attribute("name") || !pComp->Attribute("numberOfBonds")) {
						cerr<<"!!!Error.  Invalid 'Component' tag found when creating '"<<molUid<<"' of pattern '"<<patternName<<"'. Quitting"<<endl;
						return 0;
					} else {
						compId = pComp->Attribute("id");
						compName = pComp->Attribute("name");
						compBondCount = pComp->Attribute("numberOfBonds");
					}

					//Set up basic component info so we can go back to it if need be...
					component c(tempmol,compName);
					comps.insert(pair <string, component> (compId,c));

					//////////////////////////////////////////////////////
					//////////////////////////////////////////////////////
					// Handle equivalent components off reaction center differently
					// it is off reaction center if 1) it is an eq component and 2) it is not in the symMap
					if(symMap.find(compId)==symMap.end() && moltype->isEquivalentComponent(compName)) {
						//cout<<"we should treat this as a symmetric constraint"<<endl;
						//cout<<"equivalent type! :"<<compName<<endl;
						int stateConstraint = -1;
						if(pComp->Attribute("state")) {
							string compStateValue = pComp->Attribute("state");
							if(compStateValue!="*" && compStateValue!="?") {
								if(isRelativeProductStateAnnotation(pComp, moltype)) {
									// The StateChange operation applies PLUS/MINUS.
								} else if(allowedStates.find(molName+"_"+compName+"_"+compStateValue)==allowedStates.end()) {
									cerr<<"You are trying to give a pattern of type '"<<molName<<"', but you gave an "<<endl;
									cerr<<"invalid state! The state you gave was: '"<<compStateValue<<"'.  Quitting now."<<endl;
									return 0;
								} else {
									//State is a valid allowed state, so push it onto our list
									stateConstraint = allowedStates.find(molName+"_"+compName+"_"+compStateValue)->second;
								}
							}
						}

						//Check it as a binding site...
						int bondConstraint = TemplateMolecule::NO_CONSTRAINT;
						if(pComp->Attribute("numberOfBonds")) {
							string numOfBonds = pComp->Attribute("numberOfBonds");
							int numOfBondsInt = -1;

							//const int MUST_BE_OCCUPIED = -2;
							//const int EITHER_WAY_WORKS = -3;
							if(numOfBonds.compare("+")==0) {
								bondConstraint = TemplateMolecule::OCCUPIED;
							} else if(numOfBonds.compare("*")==0) {
								bondConstraint = TemplateMolecule::NO_CONSTRAINT;
							} else if(numOfBonds.compare("?")==0) {
								bondConstraint = TemplateMolecule::NO_CONSTRAINT;
							} else {
								try {
									numOfBondsInt = NFutil::convertToInt(numOfBonds);
								} catch (std::runtime_error e) {
									cerr<<"I couldn't parse the numberOfBonds value when creating pattern: "<<patternName<<endl;
									cerr<<e.what()<<endl;
									return 0;
								}

								if(numOfBondsInt==0) {
									bondConstraint = TemplateMolecule::EMPTY;
								} else if (numOfBondsInt==1) {
									bondConstraint = TemplateMolecule::OCCUPIED;
									bSiteSiteMapping[compId] = compName;
									bSiteMolMapping[compId] = tMolecules.size();
								} else {
									cerr<<"I can only handle a site that has 0 or 1 bonds in pattern: "<<patternName<<endl;
									cerr<<"You gave me "<<numOfBondsInt<<" instead for component "<<compName<<endl;
									return 0;
								}
							}
						}
						tempmol->addSymCompConstraint(compName,compId,bondConstraint,stateConstraint);

					//////////////////////////////////////////////////////
					//////////////////////////////////////////////////////
					//////////////////////////////////////////////////////
					} else {
						//cout<<"can be mapped as a symmetric component, or is not a symmetric component"<<endl;
						//Read in a state, if it is in fact has an associated state
						if(pComp->Attribute("state")) {
							string compStateValue = pComp->Attribute("state");

							//Make sure the given state is allowed (we allow for wildcards...)
							if(compStateValue!="*" && compStateValue!="?") {
								if(isRelativeProductStateAnnotation(pComp, moltype)) {
									// The StateChange operation applies PLUS/MINUS.
								} else if(allowedStates.find(molName+"_"+compName+"_"+compStateValue)==allowedStates.end()) {
									cerr<<"You are trying to give a pattern of type '"<<molName<<"', but you gave an "<<endl;
									cerr<<"invalid state! The state you gave was: '"<<compStateValue<<"'.  Quitting now."<<endl;
									return 0;
								} else {
									//State is a valid allowed state, so push it onto our list
									int stateValueInt = allowedStates.find(molName+"_"+compName+"_"+compStateValue)->second;

									//Make sure we catch symmetric components in the case of a state change...
									component *symC;  //cout<<"state value: "<< compId;
									if(!lookup(symC, compId, comps, symMap)) {
										cerr<<"Could not find the symmetric component when creating a component state, but there\n";
										cerr<<"should have been one!!  I don't know what to do, so I'll quit."<<endl;
										return 0;
									}
									stateName.push_back(symC->symPermutationName);
									stateValue.push_back(stateValueInt);
								}
							}
						}
						//Check it as a binding site...
						if(pComp->Attribute("numberOfBonds")) {
							string numOfBonds = pComp->Attribute("numberOfBonds");
							int numOfBondsInt = -1;

							//Only try to parse this bond as a number if the number
							//of bonds is not the '+' character.  The '+' character implies
							//that the site is occupied without explicitly specifying who it is
							//bound to.  Now also handles the wild card character (implying that
							//it can be bound or unbound - it doesn't matter.
							const int MUST_BE_OCCUPIED = -2;
							const int EITHER_WAY_WORKS = -3;
							if(numOfBonds.compare("+")==0) {
								numOfBondsInt = MUST_BE_OCCUPIED;
							} else if(numOfBonds.compare("*")==0) {
								numOfBondsInt = EITHER_WAY_WORKS;
							} else if(numOfBonds.compare("?")==0) {
								numOfBondsInt = EITHER_WAY_WORKS;
							} else {
								try {
									numOfBondsInt = NFutil::convertToInt(numOfBonds);
								} catch (std::runtime_error e) {
									cerr<<"I couldn't parse the numberOfBonds value when creating pattern: "<<patternName<<endl;
									cerr<<e.what()<<endl;
									return 0;
								}
							}

							//cout<<"bond value: "<< compId <<"    -  " <<numOfBondsInt<<"\n";

							//Look up this site in case we have some symmetry going on...
							component *symC;
							if(!lookup(symC, compId, comps, symMap)) {
								cerr<<"Could not find the symmetric component when creating a binding site, but there\n";
								cerr<<"should have been one!!  I don't know what to do, so I'll quit."<<endl;
								return 0;
							}

							if(numOfBondsInt==MUST_BE_OCCUPIED) {
								occupiedBondSite.push_back(symC->symPermutationName);
							} else if(numOfBondsInt==EITHER_WAY_WORKS) {
								//add nothing if either way works of course!  There
								//is no constraint (the two ways are either bonded or not bonded)
							} else if(numOfBondsInt==0) {
								emptyBondSite.push_back(symC->symPermutationName);
							} else if (numOfBondsInt==1) {
								bSiteSiteMapping[compId] = symC->symPermutationName;
								bSiteMolMapping[compId] = tMolecules.size();
							} else {
								cerr<<"I can only handle a site that has 0 or 1 bonds in pattern: "<<patternName<<endl;
								cerr<<"You gave me "<<numOfBondsInt<<" instead for component "<<compName<<endl;
								return 0;
							}
						}

					} // end if statement over symmetric components
					//////////////////////////////////////////////////////
					//////////////////////////////////////////////////////
					//////////////////////////////////////////////////////

				} //end loop over components
			} //end if statement for compenents to exist

			//Loop through the states and set the constraints we need to set
			int k=0;
			for(strVecIter = stateName.begin(); strVecIter != stateName.end(); k++, strVecIter++ )
			{
				tempmol->addComponentConstraint(*strVecIter,(int)stateValue.at(k));
			}
			for(strVecIter = emptyBondSite.begin(); strVecIter != emptyBondSite.end(); strVecIter++ )
			{
				tempmol->addEmptyComponent(*strVecIter);
			}
			for(strVecIter = occupiedBondSite.begin(); strVecIter != occupiedBondSite.end(); strVecIter++ )
			{
				tempmol->addBoundComponent(*strVecIter);
			}


			//tempmol->printDetails();


			//Update our data storage with the new template and empty out the things we don't need
			templates.insert(pair <string, TemplateMolecule *> (molUid,tempmol));
			tMolecules.push_back(tempmol);
			stateName.clear();
			stateValue.clear();
			emptyBondSite.clear();
			occupiedBondSite.clear();
		}

		//Here is where we add the bonds to the template molecules in the pattern
		Element *pListOfBonds = pListOfMol->NextSiblingElement("ListOfBonds");
		if(pListOfBonds)
		{
			//First get the information on the bonds in the complex
			Element *pBond;
			for ( pBond = pListOfBonds->FirstChildElement("Bond"); pBond != 0; pBond = pBond->NextSiblingElement("Bond"))
			{
				//First, grab the bond information that we need to set things up
				string bondId, bSite1, bSite2;
				if(!pBond->Attribute("id") || !pBond->Attribute("site1") || !pBond->Attribute("site2")) {
					cerr<<"!! Invalid Bond tag for pattern: "<<patternName<<".  Quitting."<<endl;
					return 0;
				} else {
					bondId = pBond->Attribute("id");
					bSite1 = pBond->Attribute("site1");
					bSite2 = pBond->Attribute("site2");
				}

				//if(verbose)cout<<"reading bond "<<bondId<<" which connects "<<bSite1<<" to " <<bSite2<<endl;

				//Get the information on this bond that tells us which molecules to connect
				try {

//					cout<<"here"<<endl;
//					cout<<"bSite1: "<<bSite1<<endl;
//					cout<<"bSite2: "<<bSite2<<endl;
//
//					cout<<"bSiteSiteMapping"<<endl;
//					for ( std::map< string, string>::const_iterator iter = bSiteSiteMapping.begin();
//					iter != bSiteSiteMapping.end(); ++iter )
//						cout << iter->first << '\t' << iter->second << '\n';
//					cout<<"bSiteMolMapping"<<endl;
//					for ( std::map< string, string>::const_iterator iter = bSiteSiteMapping.begin();
//					iter != bSiteSiteMapping.end(); ++iter )
//						cout << iter->first << '\t' << iter->second << '\n';



					//First look up the info from the component maps
					auto it_site1 = bSiteSiteMapping.find(bSite1);
					auto it_site1_mol = bSiteMolMapping.find(bSite1);
					auto it_site2 = bSiteSiteMapping.find(bSite2);
					auto it_site2_mol = bSiteMolMapping.find(bSite2);
					if(		it_site1!=bSiteSiteMapping.end() &&
							it_site1_mol!=bSiteMolMapping.end() &&
							it_site2!=bSiteSiteMapping.end() &&
							it_site2_mol!=bSiteMolMapping.end()
							) {

						string bSiteName1 = it_site1->second;
						int bSiteMolIndex1 = it_site1_mol->second;
						string bSiteName2 = it_site2->second;
						int bSiteMolIndex2 = it_site2_mol->second;
						TemplateMolecule::bind(tMolecules.at(bSiteMolIndex1),bSiteName1.c_str(),bSite1,
								tMolecules.at(bSiteMolIndex2),bSiteName2.c_str(),bSite2);

						//Erase the bonds to make sure we don't add them again
						bSiteSiteMapping.erase(it_site1);
						bSiteMolMapping.erase(it_site1_mol);
						bSiteSiteMapping.erase(it_site2);
						bSiteMolMapping.erase(it_site2_mol);
					} else {

						cerr<<"here"<<endl;
						cerr<<"!!!!Invalid site value for bond: '"<<bondId<<"' when creating pattern '"<<patternName<<"'. "<<endl;
						cerr<<"This may be caused because you are adding two bonds to one binding site or because you listed"<<endl;
						cerr<<"a binding site at the end of the pattern that does not exist.  Quitting"<<endl;
						return 0;
					}
				} catch (exception& e) {

					cerr<<e.what()<<endl;

					cerr<<"now here"<<endl;

					cerr<<"!!!!Invalid site value for bond: '"<<bondId<<"' when creating pattern '"<<patternName<<"'. "<<endl;
					cerr<<"This may be caused because you are adding two bonds to one binding site or because you listed"<<endl;
					cerr<<"a binding site at the end of the pattern that does not exist.  Quitting"<<endl;
					return 0;
				}
			}
		}

		//Now, we have to loop through all the bonds that we did not explicitly use, but that we set to bonded
		//this must be a constraint on our pattern.
		try {
			map<string,string>::iterator strMapit;
			for(strMapit = bSiteSiteMapping.begin(); strMapit != bSiteSiteMapping.end(); strMapit++ ) {
				string bSiteId = (*strMapit).first;
				string bSiteName = (*strMapit).second;
				int bSiteMolIndex = bSiteMolMapping.find(bSiteId)->second;

				//skip symmetric sites here, because we already considered them earlier...
				if(tMolecules.at(bSiteMolIndex)->getMoleculeType()->isEquivalentComponent(bSiteName.c_str())) {
					continue;
				}

				tMolecules.at(bSiteMolIndex)->addBoundComponent(bSiteName);
			}
		} catch (exception& e) {
			cerr<<"Something went wacky when I was parsing pattern '"<<patternName<<"'."<<endl;
			cerr<<"It happened as I was trying to add an occupied binding site to a template molecule."<<endl;
			return 0;
		}

		//Print out all the templates we made...
		//for(int k=0; k<tMolecules.size(); k++) {
		//	tMolecules.at(k)->printDetails(cout);
		//}


		//Now we have to find disjointed sets - that is whenever we have a Template
		//Molecule that is connected, but not explicitly through bonds, we have to
		//connect them via the connectedTo specification


		//cout<<"checking for disjoint sets..."<<endl;
		vector <vector <TemplateMolecule *> > sets;
		vector <int> uniqueSetId;
		int setCount = TemplateMolecule::getNumDisjointSets(tMolecules,sets,uniqueSetId);

//		cout<<"Unique Set Ids for the templates: "<<endl;
//		for(unsigned int i=0; i<uniqueSetId.size(); i++) {
//			cout<<uniqueSetId.at(i)<<endl;
//		}

		if(setCount>1) {
			// This is a product pattern, and BioNetGen writes one like this for
			// any rule that deletes a bond and joins its products with ".", as
			// in A(x!1).B(x!1) -> A(x).B(x): the products stay in one complex
			// through bonds the rule does not mention.  A product pattern is
			// never matched against molecules, so it needs no complex bookkeeping
			// and earns no warning.  Switching bookkeeping on here would also
			// come too late: see modelNeedsComplexBookkeeping().

			//Add the connected-to connections
			int tm1=0; int tm2=0;

			//connect them in order, 0 to 1, then 1 to 2, then 2 to 3...
			for(int cSet=0; cSet<(setCount-1); cSet++) {

				//cout<<"Matching up set: "<<cSet<<" to "<<cSet+1<<endl;
				for(unsigned int i=0; i<tMolecules.size(); i++) {
					if(uniqueSetId.at(i)==cSet) { tm1=i; break; }
				}
				for(unsigned int i=0; i<tMolecules.size(); i++) {
					if(uniqueSetId.at(i)==(cSet+1)) { tm2=i; break; }
				}
				int ctIndex1=tMolecules.at(tm1)->getN_connectedTo();
				int ctIndex2=tMolecules.at(tm2)->getN_connectedTo();
				tMolecules.at(tm1)->addConnectedTo(tMolecules.at(tm2),ctIndex2);
				tMolecules.at(tm2)->addConnectedTo(tMolecules.at(tm1),ctIndex1);
			}


			//for(unsigned int i=0; i<tMolecules.size(); i++) {
			//	tMolecules.at(i).addConnectedTo(tMolecules.at())
			//	tMolecules.at(i)->printDetails();
			//}

			//cout<<"traversing...  let's see if we got everyone:"<<endl;
			//vector <TemplateMolecule *> tmList;
			//TemplateMolecule::traverse(tMolecules.at(1),tmList);
			//for(unsigned int i=0; i<tmList.size(); i++) {
			//	tmList.at(i)->printDetails();
			//}


		}

		//Grab the first template molecule from the list, and arbitrarily set this as the root
		if(tMolecules.empty()){			
			if(foundTrash) {
				if(verbose) cout<<"\t\t\t\tWarning: Pattern '"<<patternName<<"' contains only Trash or Null molecules and will be ignored."<<endl;
				return 1;
			}
			cerr<<"You have a pattern named "<<patternName<<" that doesn't include any actual patterns!  (Or I just couldn't find any)"<<endl;
			cerr<<"Therefore, I see no other choice than to quit until you fix the problem."<<endl;
			return 0;
		}

		tMolecules.clear();
		bSiteMolMapping.clear();
		bSiteSiteMapping.clear();

		return 1;
	} catch (...) {
		//Here's our final catch all!
		return 0;
	}

	return 1;
}
}

int NFinput::readTemplatePattern(
		TiXmlElement * pListOfMol,
		System * s,
		map <string,int> &allowedStates,
		string patternName,
		map <string , TemplateMolecule *> &templates,
		map <string, component> &comps,
		map <string, component> &symMap,
		bool verbose,
		Compartment *defaultCompartment)
{
	return readTemplatePatternT<TiXmlElement>(pListOfMol, s, allowedStates, patternName, templates, comps, symMap, verbose, defaultCompartment);
}
