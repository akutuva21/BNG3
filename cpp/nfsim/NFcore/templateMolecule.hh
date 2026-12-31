
#ifndef TEMPLATEMOLECULE_HH_
#define TEMPLATEMOLECULE_HH_


#include "NFcore.hh"
#include <algorithm>
#include <utility>
#include <unordered_set>

namespace NFcore
{

	class MoleculeType;
	class MapGenerator;
	class Molecule;
	class MappingSet;
	class ReactantContainer;
	class Compartment;

	/* Static reactant-pattern dependencies used by the topology-aware
	 * membership filter.  These describe only matching predicates;
	 * transformation semantics remain owned by ReactionClass/TransformationSet. */
	struct MembershipPatternDependency {
		enum Kind {
			STATE_REQUIRED = 0,
			STATE_EXCLUDED = 1,
			BOND_FREE = 2,
			BOND_BOUND = 3,
			TOPOLOGY = 4,
			PARTNER_STATE_REQUIRED = 5,
			PARTNER_STATE_EXCLUDED = 6
		};
		MembershipPatternDependency() : kind(STATE_REQUIRED), moleculeType(0),
				componentIndex(-1), stateValue(-1), partnerType(0),
				partnerComponentIndex(-1), partnerStateComponentIndex(-1) {}
		Kind kind;
		MoleculeType *moleculeType;
		int componentIndex;
		int stateValue;
		MoleculeType *partnerType;
		int partnerComponentIndex;
		int partnerStateComponentIndex;
	};

	struct PairHasher {
		template <class T1, class T2>
		std::size_t operator()(const std::pair<T1, T2>& p) const {
			return std::hash<T1>{}(p.first) ^ (std::hash<T2>{}(p.second) << 1);
		}
	};

	//!  Used for matching Molecule objects to the given pattern
	/*!
	    TemplateMolecules are regular expression like objects needed to identify specific
	    configurations of connected Molecules.  Individual TemplateMolecules are derived
	    from a particular MoleculeType and inherit their set of components from their parent
	    MoleculeType.  TemplateMolecules can be connected to other TemplateMolecules through
	    component bonds forming the regular expression pattern.  An individual Molecule matches
	    an individual TemplateMolecule if they are of the same MoleculeType and their
	    component bonds and state values match.  Any component state not explicitly specified
	    in a TemplateMolecule is treated as a wild-card and will always match the corresponding
	    component of a Molecule.  For more complex patterns, an entire connected set of Molecules
	    is matched to a connected set of TemplateMolecules through a recursive algorithm that
	    checks for graph isomorphism between the two sets.  The worst case performance of the
	    recursive matching algorithm is proportional to the number of connected TemplateMolecules
	    in the pattern.  However, the average performance is much better because a match is rejected
	    as soon as a single difference in component states or molecule connectivity is found.
        @author Michael Sneddon
	 */
	class TemplateMolecule {
	public:
		TemplateMolecule(MoleculeType * moleculeType);
		~TemplateMolecule();


        // Exact root-only view for semantic adapters. Direct links to another
        // reaction root and root-local compartment constraints are retained;
        // symmetric-site and malformed graph constraints require richer
        // lowering.
        struct RootBondConstraint {
            int component;
            TemplateMolecule* partner;
            int partner_component;
            std::string partner_component_name;
            bool partner_component_symmetric;
            RootBondConstraint() : component(-1), partner(0), partner_component(-1), partner_component_symmetric(false) {}
        };
        struct RootSymmetricConstraint {
            std::string component_name;
            std::string unique_id;
            int state_constraint;
            int bond_state;
            TemplateMolecule* partner;
            std::string partner_component_name;
            int partner_component;
            bool partner_component_symmetric;
            RootSymmetricConstraint() : state_constraint(-1), bond_state(-1), partner(0), partner_component(-1), partner_component_symmetric(false) {}
        };
        struct RootLocalConstraints {
            std::vector<int> empty, occupied;
            std::vector<std::pair<int, int>> states, exclusions;
            std::vector<RootBondConstraint> bonds;
            std::vector<RootSymmetricConstraint> symmetric;
            std::vector<TemplateMolecule*> connected_to;
            std::string compartment;
        };
        bool collectRootLocalConstraints(RootLocalConstraints& output) const;
        int getBondConstraintCount() const { return n_bonds; }
        TemplateMolecule* getBondPartner(int index) const { return (index >= 0 && index < n_bonds) ? bondPartner[index] : 0; }
        int getBondComponent(int index) const { return (index >= 0 && index < n_bonds) ? bondComp[index] : -1; }
        int getBondPartnerComponent(int index) const { return (index >= 0 && index < n_bonds) ? bondPartnerCompIndex[index] : -1; }
        int getConnectedToCount() const { return n_connectedTo; }
        TemplateMolecule* getConnectedTo(int index) const { return (index >= 0 && index < n_connectedTo) ? connectedTo[index] : 0; }

		/* get functions */
		MoleculeType *getMoleculeType() const {return moleculeType;};
		string getMoleculeTypeName() const;

		int getN_symComps() const {return n_symComps; };
		int getN_symCompBonds() const {
			int symCompBondCounter=0;
			for(int i=0; i<n_symComps; i++) {
				if(symBondPartner[i]!=0) symCompBondCounter++;
			}
			return symCompBondCounter;
		}
		int getN_mapGenerators() const { return n_mapGenerators; }
		MapGenerator * getMapGenerator(int i) const { return mapGenerators[i]; }
		/* true if one of this template's map generators is for something the
		   rule does to the molecule: not a tag (a local function reference),
		   and not context (a molecule the rule leaves as it is, see
		   Transformation::isContext()) */
		bool hasChangeMapGenerator() const;
		/* true if one of this template's map generators is not context */
		bool hasNonContextMapGenerator() const;
		int getN_connectedTo() const { return n_connectedTo; };

		/* functions that allow you to set constraints */
		void addEmptyComponent(string cName);
		void addBoundComponent(string cName);
		void addComponentConstraint(string cName, string stateName);
		void addComponentConstraint(string cName, int stateValue);
		void addComponentExclusion(string cName, string stateName);
		void addComponentExclusion(string cName, int stateValue);
		void addBondExclusion(const string &cName, MoleculeType *partnerType,
				const string &partnerCompName,
				const vector<pair<string, string>> &partnerStates,
				Compartment *partnerCompartment = NULL,
				const vector<string> &partnerEmptyComps = vector<string>());
		void addBond(const string& thisBsiteName,TemplateMolecule *t2, const string& bSiteName2);

		/* Methods for adding a disjoint component to a template pattern
		 *  e.g.  X.Y
		 */
		void addConnectedTo(TemplateMolecule *t2, int otherConToIndex);
		void addConnectedTo(TemplateMolecule *t2, int otherConToIndex,bool otherHasRxnCenter);
		void clearConnectedTo();


		/* functions that allow you to set constraints for symmetric sites */
		const static int EMPTY=0;
		const static int OCCUPIED=1;
		const static int NO_CONSTRAINT=-1;
		void addSymCompConstraint(string cName, string uniqueId,
				int bondState,int stateConstraint);
		void addSymBond(const string& thisBsiteName, const string& thisCompId,
				TemplateMolecule *t2, const string& bSiteName2);

		/* static function for binding two templates together */
		static void bind(TemplateMolecule *t1, const string& bSiteName1, const string& compId1,
				TemplateMolecule *t2, const string& bSiteName2, const string& compId2);

		/* functions that provide mapping capabilities */
		void addMapGenerator(MapGenerator *mg);

		/* functions that are needed to perform TemplateMolecule operations */
		bool contains(TemplateMolecule *tempMol);
		// Matching caches use raw object pointers.  Clear them when a System is
		// destroyed so a later System cannot observe recycled addresses.
		static void clearMatchCache();

		const static bool FIND_ALL = false;
		const static bool SKIP_CONNECTED_TO = true;
		static void traverse(TemplateMolecule *tempMol, vector <TemplateMolecule *> &tmList, bool skipConnectedTo);

		/* searches the list of template molecules and identifies the number of disjoint
		   sets, and also returns the mapping onto those sets*/
		static int getNumDisjointSets(vector < TemplateMolecule * > &tMolecules,
				vector <vector <TemplateMolecule *> > &sets,
				vector <int> &uniqueSetId);

		/* functions that are needed to match to a molecule instance */
		bool compare(Molecule *m);
		bool compare(Molecule *m, ReactantContainer *rc, MappingSet *ms,bool holdMolClearToEnd=false,vector<MappingSet*>* v = 0);
		bool compareImpl(Molecule *m, ReactantContainer *rc, MappingSet *ms, bool holdMolClearToEnd, vector<MappingSet*> *symmetricMappingSet);
		bool compareProfiled(Molecule *m, ReactantContainer *rc, MappingSet *ms, bool holdMolClearToEnd, vector<MappingSet*> *symmetricMappingSet);

		/* Maps the pattern headed by this template onto m in every way that
		   differs in what the rule changes, pushing one MappingSet per match
		   onto rc and listing them in matches.  Returns false if m does not
		   match.  findSymCompForks() must have been called on the pattern. */
		bool compareAll(Molecule *m, ReactantContainer *rc, vector<MappingSet*> &matches);
		/* Records, for each symmetric component bonded in the pattern,
		   whether the templates beyond it hold a map generator other than
		   context, a tag included, so that compareAll() has to try each site
		   it can map to. */
		void findSymCompForks();
		/* true if findSymCompForks() found such a component on this template */
		bool mayFork() const;

		/* Fast matcher for the common case of one explicitly bonded reactant
		 * component with no symmetric sites, connectedTo semantics, or compartment
		 * constraints.  `used` is false when the pattern is outside that proven-safe
		 * subset, in which case callers must use compare(). */
		bool compareCompiledSimple(Molecule *m, MappingSet *ms, bool &used);
		/* Split matching from mapping materialization so rejected candidates do not
		 * activate and clear a MappingSet.  A successful match leaves the proven
		 * molecule assignment in compiledSimpleMappedScratch until the next match. */
		bool matchesCompiledSimple(Molecule *m, bool &used);
		void materializeCompiledSimple(MappingSet *ms);
		bool compiledSimpleMappingEquals(MappingSet *ms) const;
		void clear();
		void clearTemplateOnly();
		bool tryToMap(Molecule *toMap, string toMapComponent,
				Molecule *mappedFrom, string mappedFromComponent);
		bool isSymMapValid();

		/* Function to test whether two Template molecules match or compatible with each other.
		 * This is useful for testing if the reactants and products of a fired reaction will affect
		 * the reactants for another reaction
		 * @author: Arvind Rasi Subramaniam
		 */
		bool isTemplateCompatible(TemplateMolecule* tm);

		/* Component-overlap gate for -connect inference (ruleworld/nfsim#107).
		 * isTemplateCompatible() reports true when the two templates constrain
		 * disjoint component sets, which over-connects rules that share a
		 * molecule type but touch unrelated sites. This reports whether the two
		 * templates additionally share at least one explicitly specified
		 * component on the same molecule type, so connectivity inference can
		 * prune those pairs (mirroring the component check in
		 * TransformationSet::checkConnection). A template constraining no
		 * components, or one using symmetric sites (which expand to whole
		 * equivalency classes), is treated as overlapping conservatively.
		 */
		bool sharesSpecifiedComponentWith(TemplateMolecule* tm);

		/* True iff both templates are single-molecule patterns with no bonds,
		 * no symmetric components, and no disjoint parts, and impose the exact
		 * same molecule-type, compartment, bond-state, and component-state
		 * constraints — guaranteeing at most one mapping per molecule and
		 * identical matched molecule sets.
		 */
		bool hasIdenticalSingleMoleculePattern(const TemplateMolecule *other) const;


		//////////////////////////////////////////////////////////////////////////////////////////////
		//returns false if they are not symmetric, or true if they are
		static bool checkSymmetry(TemplateMolecule *tm1, TemplateMolecule *tm2, string bSite1, string bSite2);
		static bool checkSymmetryAroundBond(TemplateMolecule *tm1, TemplateMolecule *tm2, string bSite1, string bSite2);



        /* functions that handle output for debugging and error messages */
		void printErrorAndExit(string message);
		void printDetails();
		void printDetails(ostream &o);


		string getPatternString();
		void printPattern();
		void printPattern(ostream &o);

		// To get and set mapped reactant or product templatemolecule
		// Arvind Rasi Subramaniam
		void setMappedPartner(TemplateMolecule * tm) {mappedTm = tm;};
		TemplateMolecule * getMappedPartner() {return mappedTm;};

		bool isMoleculeTypeAndComponentPresent(MoleculeType * mt, int cIndex);
		
		/* Compartment constraints for cBNGL */
		Compartment* getCompartment() const { return compartment; }
		void setCompartment(Compartment* comp) { compartment = comp; }
		Compartment* getSpeciesCompartment() const { return speciesCompartment; }
		void setSpeciesCompartment(Compartment* comp) { speciesCompartment = comp; }
		void addExcludedCompartment(Compartment* comp) {
			if (comp != NULL && std::find(excludedCompartments.begin(), excludedCompartments.end(), comp) == excludedCompartments.end()) {
				excludedCompartments.push_back(comp);
			}
		}
		const vector<Compartment*>& getExcludedCompartments() const { return excludedCompartments; }
		string getCompartmentId() const;

		/* Collect every local state/bond/topology predicate reachable from this
		 * reactant root.  Returns false when the pattern contains semantics that
		 * this extractor deliberately does not prove local (symmetric components,
		 * connectedTo, or compartment constraints); callers must then treat the
		 * runtime reaction-role entry as unconditional. */
		bool collectMembershipDependencies(
				vector<MembershipPatternDependency> &out) const;
		/* Collect predicates attached to this root TemplateMolecule only.
		 * This is a necessary-condition prefilter for gain candidates: after an
		 * event, a molecule cannot acquire a mapping rooted here unless all of
		 * these root-local predicates already hold. */
		bool collectRootMembershipDependencies(
				vector<MembershipPatternDependency> &out) const;

	protected:

		/* Helpers used by the compiled simple matcher.  They repeat exactly the
		 * basic-component checks and MappingSet writes performed inline by
		 * compare(). */
		bool checkBasicComponents(Molecule *m);
		bool checkBonds(Molecule *m, ReactantContainer *rc, MappingSet *ms, bool holdMolClearToEnd);
		bool checkSymmetricComponents(Molecule *m, ReactantContainer *rc, MappingSet *ms, bool holdMolClearToEnd, vector<MappingSet*> *symmetricMappingSet);
		bool isSymBondCandidate(Molecule *m, int c, int site);
		void mapMolecule(Molecule *m, MappingSet *ms, vector<MappingSet*> *symmetricMappingSet);
		bool checkConnectedMolecules(Molecule *m, ReactantContainer *rc, MappingSet *ms, bool holdMolClearToEnd, bool head);

		struct CompiledSimpleNode {
			CompiledSimpleNode() : tm(0), parent(-1), parentComp(-1), selfComp(-1) {}
			TemplateMolecule *tm;
			int parent;
			int parentComp;
			int selfComp;
		};
		struct CompiledSimpleEdge {
			CompiledSimpleEdge() : a(-1), b(-1), compA(-1), compB(-1) {}
			int a,b,compA,compB;
		};
		void buildCompiledSimpleMatcher();
		bool compiledSimpleMatcherBuilt;
		bool compiledSimpleMatcherSafe;
		vector<CompiledSimpleNode> compiledSimpleNodes;
		vector<CompiledSimpleEdge> compiledSimpleBackEdges;
		vector<int> compiledSimpleMapOrder;
		vector<Molecule *> compiledSimpleMappedScratch;

		static int TotalTemplateMoleculeCount;

		MoleculeType *moleculeType;
		int uniqueTemplateID;

		// Handling of transformations
		int n_mapGenerators;
		MapGenerator **mapGenerators;


		///////////////////////////////
		////  There are two classes of things we have to match that must
		////  be handled separately...
		////  1) unique components
		////  2) symmetric components


		// Which of the unique components must be empty (no bonds)
		int n_emptyComps;
		int *emptyComps; 

		// Which of the unique components must be occupied (bonded to something, something
		// that is not specified)
		int n_occupiedComps;
		int *occupiedComps;

		// State value constraints
		int n_compStateConstraint;
		int *compStateConstraint_Comp; //index of the constrained component
		int *compStateConstraint_Constraint; //the constrained value

		// State value exclusions (state != exclusion)
		int n_compStateExclusion;
		int *compStateExclusion_Comp;
		int *compStateExclusion_Exclusion;

		// Bond-partner exclusions (site must NOT be bound to matching partner/site/states)
		struct BondExclusion {
			int compIndex;
			MoleculeType *partnerType;
			int partnerCompIndex;
			vector<pair<int, int>> partnerStates;
			vector<int> partnerEmptyComps;
			Compartment *partnerCompartment = NULL;
		};
		vector<BondExclusion> bondExclusions;
		vector<Compartment*> excludedCompartments;
		bool matchesBondExclusions(Molecule *m) const;

		// The set of connections that a particular site is connected to
		int n_bonds;
		int *bondComp;
		string *bondCompName;
		TemplateMolecule **bondPartner;
		string *bondPartnerCompName; //used if nonsymmetric bond is connected to partner symmetric site
		int *bondPartnerCompIndex; //used if nonsymmetric bond is connected to partner nonsymmetric site else =-1
		bool *hasVisitedBond;


		//This stores disjoint sets, in other words, this Template is
		//connected to some other Template via .. the dot operator "."
		int n_connectedTo;
		TemplateMolecule ** connectedTo;
		bool *hasTraversedDownConnectedTo;
		int *otherTemplateConnectedToIndex;
		bool *connectedToHasRxnCenter;


		//////////  Handling symmetric components
		int n_symComps;
		string *symCompName;
		string *symCompUniqueId; //Used to match up a particular component when creating bonds
		int *symCompStateConstraint;
		int *symCompBoundState;  //either Empty (0), Occupied (1), or No constraint(2)
		TemplateMolecule **symBondPartner; //the bound template, if this component is bound
		string *symBondPartnerCompName;
		int *symBondPartnerCompIndex;
		vector < vector <int> > canBeMappedTo; //might want to change this to a 2d array for memory/speed?
		bool *hasTraversedDownSym;
		vector <bool> symCompMayFork; //see findSymCompForks()

		//Used when matching to a given molecule
		int n_totalComps;
		bool *isSymCompMapped;
		bool *compIsAlwaysMapped;

		Molecule *matchMolecule;
		bool hasVisitedThis;


		//For depth first traversals on a template molecule
		static queue <TemplateMolecule *> q;
		static queue <int> d;
		static vector <TemplateMolecule *>::iterator tmVecIter;
		static list <TemplateMolecule *>::iterator tmIter;

		// Variables added to support iteration limits in disjoint pattern matching.
		static int s_disjointIterCount;
		static const int MAX_DISJOINT_ITER = 100000;
		static bool s_inDisjointMatch;
		static std::unordered_set<std::pair<TemplateMolecule*, Molecule*>, PairHasher> s_failedMatchCache;

		// The choices compareAll() steps through: a decision is a symmetric
		// component whose bonded molecule could be any of several, each giving
		// a different match.  For each decision of the current run, in the order
		// they are reached, s_matchingCandidates lists the candidate sites whose
		// partner matches (by their order among the candidates), s_choice the
		// one picked from that list and s_nChoices its length.
		static bool s_enumerating;
		static vector <int> s_choice;
		static vector <int> s_nChoices;
		static vector < vector <int> > s_matchingCandidates;
		static unsigned int s_nextDecision;
		static bool s_choiceFailed;

		// For tracking the reactant or product that this TemplateMolecule is
		// transformed into
		TemplateMolecule * mappedTm;

		/* Compartment for cBNGL spatial models */
		Compartment *compartment;
		Compartment *speciesCompartment;

	};

}


#endif
