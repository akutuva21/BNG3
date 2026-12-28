#ifndef BASICREACTIONS_HH_
#define BASICREACTIONS_HH_


#include "../NFreactions.hh"




using namespace std;

namespace NFcore
{
	/* Helpers for counting a pure context reactant the way BioNetGen does: one
	 * reaction instance per matching complex rather than one per matching
	 * molecule.  See ReactionClass::contextCountsPerComplex. */

	/*! Number of distinct complexes represented among a reactant list's matches. */
	int countDistinctComplexes(ReactantList *rl, const System *sys = 0);

	/*! Same, for a DOR reactant's tree. */
	int countDistinctComplexes(ReactantTree *tree, const System *sys = 0);

	/*! Sum of one representative rate factor per distinct complex in a DOR tree.
	    Exact: it sums the same terms BNG would count instances for. */
	double perComplexRateFactorSum(ReactantTree *tree);
	void collectReactantRepresentatives(ReactantList *rl, bool perComplex,
			std::vector<MappingSet*> &out, std::vector<int> *flatIndices = 0);
	void collectReactantRepresentatives(ReactantTree *tree, bool perComplex,
			std::vector<MappingSet*> &out, std::vector<int> *flatIndices = 0);
	void pickPerComplexFromTree(ReactantTree *tree, MappingSet *&ms, double targetValue);
	void pickRandomPerComplex(ReactantList *rl, MappingSet *&ms, NfsimRNG &rng);

	class BasicRxnClass : public ReactionClass {
		public:
			BasicRxnClass(string name, double baseRate, string baseRateName, TransformationSet *transformationSet, System *s);
			virtual ~BasicRxnClass();

			virtual void init() override;
			virtual void prepareForSimulation() override;

			//JJT: checks if there's an existing mapping set in *m equal to *ms that maps to this reaction

			virtual bool tryToAdd(Molecule *m, unsigned int reactantPos) override;
			virtual bool tryToAddWithIndex(Molecule *m, unsigned int reactantPos,
					int rxnIndex) override;
			virtual void remove(Molecule *m, unsigned int reactantPos) override;
			virtual double update_a() override;
			/* DirectSelector mirrors every Basic/Functional/MM propensity update and
			 * refactor, so zero-propensity Basic-family channels can be omitted from
			 * the order-preserving scan without changing reaction order or RNG use. */
			virtual bool supportsSparseSelection() const override { return true; }
			virtual bool supportsLazySparseSelection() const override { return !supportsCompactPartnerPoolScale(); }
			bool hasPerComplexCount() const {
				for (unsigned int i = 0; i < n_reactants; ++i) {
					if (countsOncePerComplex(i)) return true;
				}
				return false;
			}
			virtual bool propensityDependsOnlyOnMembership() const override { return !hasPopulationReactant() && !requiresFilteredReactantCounts() && !hasPerComplexCount() && !dynamicCompartmentVolumeScaling; }
			virtual void notifyRateFactorChange(Molecule * m, int reactantIndex, int rxnListIndex) override;
			virtual int getReactantCount(unsigned int reactantIndex) const override;
			virtual int getCorrectedReactantCount(unsigned int reactantIndex) const override;
			virtual void collectReactantComplexKeys(unsigned int reactantIndex, vector<int> &out) const override;
			virtual ReactantContainer *getReactantContainer(unsigned int r) const override { return reactantLists[r]; }
			virtual void markContextReactantsMayShareComplexes() override {
				for (unsigned int i = 0; i < n_reactants; ++i) {
					if (contextCountsPerComplex[i] && reactantLists[i] != 0)
						reactantLists[i]->markMayShareComplexes();
				}
			}

			virtual void printFullDetails() const override;

			virtual void listMatchIds(vector <int> &ids) const override;

		protected:
					virtual void pickRuleMonkeyMappingSets(double randNumber) const override;
					virtual double exactRuleMonkey_a();
					bool isRuleMonkeySameComponents() const;
					double ruleMonkeyCombinationCount() const;

		protected:
			virtual void pickMappingSets(double randNumber) const override;
			// AS-6/22
			bool connectivityFlag;
			bool ruleMonkeyFastHomodimer;

			ReactantList **reactantLists;
	};


	class FunctionalRxnClass : public BasicRxnClass {

		public:
			FunctionalRxnClass(string name, GlobalFunction *gf, TransformationSet *transformationSet, System *s);
			FunctionalRxnClass(string name, CompositeFunction *cf, TransformationSet *transformationSet, System *s);

			virtual ~FunctionalRxnClass();

			virtual double update_a() override;
			// update_a() multiplies volumeConversionFactor directly, so the
			// reactant compartment conversion is stored there.
			virtual bool appliesVolumeConversionFactor() const override { return true; }
			virtual bool isNonlinearRateLaw() const override { return true; }
			virtual bool usesPerComplexCountForNonlinearThinning(unsigned int r) const override {
				return cf != 0 && cf->getNumOfReactantCounts() > static_cast<int>(r) &&
					r < n_reactants && matchOncePerReactant[r];
			}
			virtual bool propensityDependsOnlyOnMembership() const override {
				if (hasPopulationReactant() || requiresFilteredReactantCounts() || hasPerComplexCount()) return false;
				return (gf != 0 && gf->isRuntimeInvariant()) ||
					(cf != 0 && cf->isMembershipOnlyRate());
			}
			virtual double exactRuleMonkey_a() override;
			virtual void pickRuleMonkeyMappingSets(double randNumber) const override { BasicRxnClass::pickRuleMonkeyMappingSets(randNumber); }
			virtual void printDetails() const override;
			GlobalFunction *getGlobalFunction() const { return gf; }
			CompositeFunction *getCompositeFunction() const { return cf; }

		protected:
			GlobalFunction *gf;
			CompositeFunction *cf;
			vector<int> reactantCountBuffer;
	};

	class MMRxnClass : public BasicRxnClass {

		public:
			MMRxnClass(string name, double kcat, double Km, TransformationSet *transformationSet, System *s);
			MMRxnClass(string name, double kcat, double Km, TransformationSet *transformationSet, System *s,
				const std::string& kcatParameterName, const std::string& kmParameterName);
			virtual ~MMRxnClass();

			void setRateParameterNames(const std::string& kcatName, const std::string& kmName);
			void setRateExpressions(std::function<double()> kcatExpr, std::function<double()> kmExpr);
			virtual void resetBaseRateFromSystemParamter() override;

			virtual double update_a() override;
			// MM builds its propensity from kcat/Km and applies the reactant
			// compartment conversion through volumeConversionFactor.
			virtual bool appliesVolumeConversionFactor() const override { return true; }
			virtual bool propensityDependsOnlyOnMembership() const override { return !hasPopulationReactant() && !requiresFilteredReactantCounts() && !hasPerComplexCount() && !dynamicCompartmentVolumeScaling; }
				virtual double exactRuleMonkey_a() override;
				virtual void pickRuleMonkeyMappingSets(double randNumber) const override { BasicRxnClass::pickRuleMonkeyMappingSets(randNumber); }
			virtual void printDetails() const override;

			virtual bool isNonlinearRateLaw() const override { return true; }
			// The substrate count enters the law through sFree, so a substrate
			// counted once per match cannot be thinned to once per complex.
			virtual bool canThinToOncePerComplex() const override { return false; }

		protected:
			double Km;
			double kcat;
			double sFree;
			std::string kcatParameterName;
			std::string kmParameterName;
			std::function<double()> kcatExpression;
			std::function<double()> kmExpression;
		};

	class SatRxnClass : public BasicRxnClass {
		public:
			SatRxnClass(string name, vector<double> saturationConstants,
			            TransformationSet *transformationSet, System *s);
			virtual ~SatRxnClass();

			void setConstantParameterNames(const std::vector<std::string>& names);
			void setConstantExpressions(std::vector<std::function<double()>> exprs);
			virtual void resetBaseRateFromSystemParamter() override;

			virtual bool isNonlinearRateLaw() const override { return true; }
			virtual bool usesPerComplexCountForNonlinearThinning(unsigned int) const override { return true; }
			virtual double update_a() override;
			// Sat's update_a() already multiplies volumeConversionFactor.
			virtual bool appliesVolumeConversionFactor() const override { return true; }
			virtual double exactRuleMonkey_a() override;
			virtual void pickRuleMonkeyMappingSets(double randNumber) const override { BasicRxnClass::pickRuleMonkeyMappingSets(randNumber); }
			virtual void printDetails() const override;

		protected:
			vector<double> saturationConstants;
			std::vector<std::string> constantParameterNames;
			std::vector<std::function<double()>> constantExpressions;
	};

	class HillRxnClass : public BasicRxnClass {
		public:
			HillRxnClass(string name, double vmax, double kh, double exponent,
			             TransformationSet *transformationSet, System *s);
			virtual ~HillRxnClass();

			void setConstantParameterNames(const std::vector<std::string>& names);
			void setConstantExpressions(std::vector<std::function<double()>> exprs);
			virtual void resetBaseRateFromSystemParamter() override;

			virtual bool isNonlinearRateLaw() const override { return true; }
			virtual bool usesPerComplexCountForNonlinearThinning(unsigned int) const override { return true; }
			virtual double update_a() override;
			// Hill's update_a() already multiplies volumeConversionFactor.
			virtual bool appliesVolumeConversionFactor() const override { return true; }
			virtual double exactRuleMonkey_a() override;
			virtual void pickRuleMonkeyMappingSets(double randNumber) const override { BasicRxnClass::pickRuleMonkeyMappingSets(randNumber); }
			virtual void printDetails() const override;

		protected:
			double vmax;
			double kh;
			double exponent;
			std::vector<std::string> constantParameterNames;
			std::vector<std::function<double()>> constantExpressions;
	};


	class DORRxnClass : public ReactionClass {
		public:
			DORRxnClass(
					string name,
					double baseRate,
					string baseRateName,
					TransformationSet *transformationSet,
					CompositeFunction *function,
					vector <string> &lfArgumentPointerNameList,
					System *s);
			/* Internal constructor for reactions whose rate factor is supplied by
			 * another mapping-local evaluator rather than a BNGL local function. */
			DORRxnClass(
					string name,
					double baseRate,
					string baseRateName,
					TransformationSet *transformationSet,
					int dorReactantIndex,
					System *s);
			DORRxnClass(
					string name,
					double baseRate,
					string baseRateName,
					TransformationSet *transformationSet,
					int dorReactantIndex,
					System *s,
					unsigned int reactantListInitialCapacity,
					unsigned int reactantTreeInitialCapacity,
					bool allocateReactantLists);
			virtual ~DORRxnClass();

			virtual void init() override;
			virtual void prepareForSimulation() override {};
			virtual bool tryToAdd(Molecule *m, unsigned int reactantPos) override;
			virtual void remove(Molecule *m, unsigned int reactantPos) override;
			virtual double update_a() override;

			virtual int getDORreactantPosition() const override { return DORreactantIndex; };
			CompositeFunction *getCompositeFunction() const { return cf; };

			//JJT: checks if there's an existing mapping set in *m equal to *ms that maps to this reaction

			virtual void notifyRateFactorChange(Molecule * m, int reactantIndex, int rxnListIndex) override;
			virtual bool isNonlinearRateLaw() const override { return true; }
			virtual void markGlobalObservableDirty() override { globalObsDirty = true; }
			virtual int getReactantCount(unsigned int reactantIndex) const override;
			virtual int getCorrectedReactantCount(unsigned int reactantIndex) const override;
			virtual void collectReactantComplexKeys(unsigned int reactantIndex, vector<int> &out) const override;
			virtual ReactantContainer *getReactantContainer(unsigned int r) const override {
				return r == (unsigned)DORreactantIndex
					? static_cast<ReactantContainer *>(reactantTree)
					: static_cast<ReactantContainer *>(reactantLists[r]); }
			virtual void markContextReactantsMayShareComplexes() override {
				for (unsigned int i = 0; i < n_reactants; ++i) {
					if (!contextCountsPerComplex[i]) continue;
					if (i == (unsigned)DORreactantIndex) {
						if (reactantTree != 0) reactantTree->markMayShareComplexes();
					} else if (reactantLists[i] != 0) {
						reactantLists[i]->markMayShareComplexes();
					}
				}
			}

			virtual void printDetails() const override;
			virtual void printFullDetails() const override {};

			void directAddForDebugging(Molecule *m);
			void printTreeForDebugging();

			static void test1(System *s);

				protected:
					virtual void pickRuleMonkeyMappingSets(double randNumber) const override;
					virtual double exactRuleMonkey_a();

		protected:
			virtual double evaluateLocalFunctions(MappingSet *ms);
			void refreshTimeDependentLocalFunctions();

			virtual void pickMappingSets(double randNumber) const override;

			virtual double pickLocalFunctionParameter(MappingSet *ms, int, vector <MoleculeType *>*, int*);

			ReactantList **reactantLists;
			ReactantTree *reactantTree;



			CompositeFunction *cf;
			bool hasRefreshedTimeDependentLocalFunctions;
			double lastTimeDependentLocalFunctionRefresh;
			bool globalObsDirty = false;
			vector<int> lastEvaluatedReactantCounts;

			//Parameters to keep track of local functions
			int DORreactantIndex;

			int n_argMolecules;
			int * argIndexIntoMappingSet;
			Molecule ** argMappedMolecule;
			int * argScope;


			//vector <int> argIndexIntoMappingSet;



			//vector <LocalFunction *> lfList;
			//vector <int> indexIntoMappingSet;
			//vector <double> localFunctionValue;

	};

	/*
	 * Compact Arrhenius energy reaction. This uses the DOR mapping tree to
	 * select a reaction-center molecule with its context-dependent rate factor,
	 * without materializing one reaction class per boolean context state.
	 */
	class EnergyRxnClass : public DORRxnClass {
		public:
			EnergyRxnClass(
					string name,
					double baseRate,
					string baseRateName,
					TransformationSet *transformationSet,
					int dorReactantIndex,
					const EnergyBindingContext &context,
					double phi,
					double RT,
					bool isForward,
					System *s);
			virtual ~EnergyRxnClass();
			virtual bool usesIncrementalMembership() const override {
				return simpleMembership;
			}
			virtual bool usesSimpleEnergyMembership() const override {
				return simpleMembership;
			}
			virtual bool membershipDecisionIsTypeInvariant() const override {
				return simpleMembership;
			}
			virtual bool supportsSparseSelection() const override {
				return simpleMembership;
			}
			virtual bool canUseDirectProductList() const override;
			virtual bool getIncrementalMembershipChange(
					IncrementalMembershipChange &change) const override;
			virtual bool getCompactMembershipIndexInfo(
					unsigned int reactantPos,
					int &reactionCenterComponent,
					std::uint64_t &contextComponentMask,
					unsigned int &minimumContextComponents) const override;
			virtual bool shouldUpdateMembership(
					Molecule *m, ReactionClass *firedReaction,
					bool directProduct) const override;
			virtual bool shouldUpdateMembershipForChange(
					Molecule *m,
					const IncrementalMembershipChange &change) const override;
			virtual bool canSkipIndirectMembership(
					ReactionClass *firedReaction) const override;
			virtual bool checkPreFireConditions(
					MappingSet **mappingSets) const override;
			virtual CompactPartnerPool *getCompactPartnerPool() const override {
				return partnerPool;
			}
			virtual bool getCompactPartnerPoolInfo(
					unsigned int reactantPos, int &partnerComponent) const override {
				if (!simpleMembership || !isForward || reactantPos != 1 ||
						partnerComponentIndex < 0)
					return false;
				partnerComponent = partnerComponentIndex;
				return true;
			}
			virtual bool refreshCompactPartnerPool(
					Molecule *m, unsigned int reactantPos) override;
			virtual bool supportsCompactPartnerPoolUpdate() const override {
				return simpleMembership && isForward;
			}
			virtual bool supportsCompactPartnerPoolScale() const override {
				return simpleMembership && isForward && !useRuleMonkey;
			}
			virtual bool supportsDeferredMembershipUpdate() const override {
				return simpleMembership;
			}
			virtual bool tryToAddAndReportChange(
					Molecule *m, unsigned int reactantPos) override;
			virtual bool tryToAddWithIndex(
					Molecule *m, unsigned int reactantPos, int rxnIndex) override;
			virtual bool tryToAddAndReportChangeWithIndex(
					Molecule *m, unsigned int reactantPos, int rxnIndex) override;
			virtual bool tryToAdd(Molecule *m, unsigned int reactantPos) override;
			virtual void remove(Molecule *m, unsigned int reactantPos) override;
			virtual double update_a() override;
			virtual double get_a() const override;
			virtual double getCompactPartnerPoolCoefficient() const override;
			virtual double update_a_for_compact_partner_pool(int poolSize) override;
			virtual void notifyRateFactorChange(
					Molecule *m, int reactantIndex, int rxnListIndex) override;
			virtual int getReactantCount(unsigned int reactantIndex) const override;
			virtual int getCorrectedReactantCount(unsigned int reactantIndex) const override;
			void setLiveEnergyExpressions(
					std::function<double()> phiExprFn,
					std::function<double()> ea0ExprFn,
					double barrierVal,
					double ea0Val = 0.0,
					std::function<double(EnergyFunction*)> barrierExprFn = {});
			virtual void resetBaseRateFromSystemParamter() override;

		protected:
			virtual void pickMappingSets(double randNumber) const override;
			virtual double evaluateLocalFunctions(MappingSet *ms) override;
			virtual void pickRuleMonkeyMappingSets(double randNumber) const override;
			virtual double exactRuleMonkey_a() override;
			bool tryToAddCompact(
					Molecule *m, unsigned int reactantPos, int rxnIndex = -1);

		private:
			vector<EnergyPatternTerm> conditionalTerms;
			vector<int> basePatternIndices;
			vector<int> conditionComponentIndices;
			vector<MoleculeType *> conditionPartnerTypes;
			vector<int> conditionPartnerCompIndices;
			bool requiresPartnerCheck;
			vector<std::uint64_t> conditionalComponentMasks;
			bool componentMaskFastPath;
			bool simpleMembership;
			bool compactFactorizedPropensity;
			bool compactForwardPartnerPropensity;
			bool compactReversePropensity;
			bool preFireBindingFastPath;
			int reactionCenterComponentIndex;
			int partnerComponentIndex;
			MoleculeType *partnerMoleculeType;
			CompactPartnerPool *partnerPool;
			MappingSet *compactPartnerMappingSet;
			double compactRateFactor;
			double baseEnergy;
			double phi;
			double RT;
			bool isForward;
			std::function<double()> phiExpression;
			std::function<double()> ea0Expression;
			std::function<double(EnergyFunction*)> barrierExpression;
			double barrierEnergy;
			double staticEa0 = 0.0;
			std::uint64_t weightedDependencyMask;
			bool dependencyMaskValid;
			bool singleConditionalTermFastPath;
			double baseEnergyRateFactor;
			double conditionedEnergyRateFactor;
			bool multiConditionalTermFastPath;
			vector<double> conditionalRateFactors;
			unsigned int minimumConditionalBits;

			void rebuildFactorCache();
			bool conditionMatchesMolecule(Molecule *weightedMolecule, unsigned int ci) const;
			void refreshCompactRateFactor();

			bool dependsOnEndpoint(
					MoleculeType *targetMoleculeType,
					MoleculeType *changedMoleculeType,
					int changedComponentIndex) const;
	};

	/* A reaction class with DOR calculations on two reactants.
	 * The rate function must be factored as  f(x,y) = g(x)*h(y)
	 * */
	class DOR2RxnClass : public ReactionClass {
		public:
			DOR2RxnClass(
					string name,
					double baseRate,
					string baseRateName,
					TransformationSet *transformationSet,
					CompositeFunction *function1,
					CompositeFunction *function2,
					vector <string> &lfArgumentPointerNameList1,
					vector <string> &lfArgumentPointerNameList2,
					System *s);
			virtual ~DOR2RxnClass();

			virtual void init() override;
			virtual void prepareForSimulation() override {};
			virtual bool tryToAdd(Molecule *m, unsigned int reactantPos) override;
			virtual void remove(Molecule *m, unsigned int reactantPos) override;
			virtual double update_a() override;

			virtual int getDORreactantPosition()  const override { return DORreactantIndex1; };
			virtual int getDORreactantPosition2() const override { return DORreactantIndex2; };
			CompositeFunction *getCompositeFunction1() const { return cf1; };
			CompositeFunction *getCompositeFunction2() const { return cf2; };

			virtual void notifyRateFactorChange(Molecule * m, int reactantIndex, int rxnListIndex) override;
			virtual bool isNonlinearRateLaw() const override { return true; }
			virtual void markGlobalObservableDirty() override { globalObsDirty = true; }
			virtual int getReactantCount(unsigned int reactantIndex) const override;
			virtual int getCorrectedReactantCount(unsigned int reactantIndex) const override;
			virtual void collectReactantComplexKeys(unsigned int reactantIndex, vector<int> &out) const override;
			virtual ReactantContainer *getReactantContainer(unsigned int r) const override {
				if (r == (unsigned)DORreactantIndex1) return reactantTree1;
				if (r == (unsigned)DORreactantIndex2) return reactantTree2;
				return reactantLists[r]; }
			virtual void markContextReactantsMayShareComplexes() override {
				for (unsigned int i = 0; i < n_reactants; ++i) {
					if (!contextCountsPerComplex[i]) continue;
					if (i == (unsigned)DORreactantIndex1) {
						if (reactantTree1 != 0) reactantTree1->markMayShareComplexes();
					} else if (i == (unsigned)DORreactantIndex2) {
						if (reactantTree2 != 0) reactantTree2->markMayShareComplexes();
					} else if (reactantLists[i] != 0) {
						reactantLists[i]->markMayShareComplexes();
					}
				}
			}

			virtual void printDetails() const override;
			virtual void printFullDetails() const override {};

			void directAddForDebugging(Molecule *m);
			void printTreeForDebugging();

			static void test1(System *s);

			public:
				virtual void pickRuleMonkeyMappingSets(double randNumber) const override;
				virtual double exactRuleMonkey_a();

		protected:
			virtual double evaluateLocalFunctions1(MappingSet *ms);
			virtual double evaluateLocalFunctions2(MappingSet *ms);
			void refreshTimeDependentLocalFunctions();

			virtual void pickMappingSets(double randNumber) const override;

			ReactantList **reactantLists;
			ReactantTree *reactantTree1;
			ReactantTree *reactantTree2;


			CompositeFunction *cf1;
			CompositeFunction *cf2;
			bool hasRefreshedTimeDependentLocalFunctions;
			double lastTimeDependentLocalFunctionRefresh;
			bool globalObsDirty = false;
			vector<int> lastEvaluatedReactantCounts;

			//Parameters to keep track of local functions
			int DORreactantIndex1;
			int DORreactantIndex2;

			int n_argMolecules1;
			int n_argMolecules2;
			int * argIndexIntoMappingSet1;
			int * argIndexIntoMappingSet2;
			Molecule ** argMappedMolecule1;
			Molecule ** argMappedMolecule2;
			int * argScope1;
			int * argScope2;

	};

}







#endif /*BASICREACTIONS_HH_*/
