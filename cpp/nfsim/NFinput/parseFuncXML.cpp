#include "NFinput.hh"
#include <algorithm>
#include <cerrno>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <sstream>
#include <stdexcept>





using namespace NFinput;
using namespace std;

namespace {

string tfun_trim_copy(string s) {
	while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) {
		s.erase(s.begin());
	}
	while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) {
		s.pop_back();
	}
	return s;
}

string tfun_to_lower_copy(string s) {
	std::transform(s.begin(), s.end(), s.begin(),
		[](unsigned char c) { return static_cast<char>(std::tolower(c)); });
	return s;
}

bool tfun_is_time_name(const string &name) {
	string normalized = tfun_to_lower_copy(tfun_trim_copy(name));
	return normalized == "time" || normalized == "t" ||
		normalized == "time()" || normalized == "t()";
}

bool tfun_parse_csv_numbers(const string &csv, vector<double> &values, string &error) {
	values.clear();
	std::stringstream ss(csv);
	string token;
	while (std::getline(ss, token, ',')) {
		token = tfun_trim_copy(token);
		if (token.empty()) {
			error = "encountered empty numeric token";
			return false;
		}

		const char *start = token.c_str();
		char *end = NULL;
		errno = 0;
		double v = std::strtod(start, &end);
		if (start == end || errno == ERANGE) {
			error = "invalid numeric token '" + token + "'";
			return false;
		}
		while (*end != '\0' && std::isspace(static_cast<unsigned char>(*end))) {
			++end;
		}
		if (*end != '\0') {
			error = "unexpected trailing characters in token '" + token + "'";
			return false;
		}
		if (!std::isfinite(v)) {
			error = "non-finite numeric token '" + token + "'";
			return false;
		}
		values.push_back(v);
	}

	if (values.empty()) {
		error = "no numeric values were provided";
		return false;
	}
	return true;
}

bool parseScopedCounterCall(const string &text,
                            const vector<string> &argNames,
                            string &obsName,
                            int &scopeIdx) {
	const string::size_type openPar = text.find('(');
	const string::size_type closePar = text.find(')', openPar == string::npos ? 0 : openPar);
	if (openPar == string::npos || closePar == string::npos || closePar <= openPar) {
		return false;
	}
	const string trailing = tfun_trim_copy(text.substr(closePar + 1));
	if (!trailing.empty()) return false;
	obsName = tfun_trim_copy(text.substr(0, openPar));
	const string arg = tfun_trim_copy(text.substr(openPar + 1, closePar - openPar - 1));
	if (obsName.empty() || arg.empty()) return false;
	for (size_t i = 0; i < argNames.size(); ++i) {
		if (argNames[i] == arg) {
			scopeIdx = static_cast<int>(i);
			return true;
		}
	}
	return false;
}

bool isIdentifierBoundary(const string &text, string::size_type pos, string::size_type len) {
	if (pos > 0) {
		const unsigned char prev = static_cast<unsigned char>(text[pos - 1]);
		if (std::isalnum(prev) || prev == '_') return false;
	}
	if (pos + len < text.size()) {
		const unsigned char next = static_cast<unsigned char>(text[pos + len]);
		if (std::isalnum(next) || next == '_') return false;
	}
	return true;
}

bool containsReactantCountCall(const string &text) {
	for (string::size_type pos = text.find("reactant_");
	     pos != string::npos;
	     pos = text.find("reactant_", pos + 1)) {
		if (pos > 0) {
			const unsigned char prev = static_cast<unsigned char>(text[pos - 1]);
			if (std::isalnum(prev) || prev == '_') continue;
		}
		if (pos + 9 < text.size() && text[pos + 9] >= '1' && text[pos + 9] <= '9') {
			if (pos + 10 >= text.size() ||
			    (!std::isalnum(static_cast<unsigned char>(text[pos + 10])) && text[pos + 10] != '_')) {
				return true;
			}
		}
	}
	return false;
}

}  // namespace



bool createLocalFunctionWithTfunCounter(string name,
			string expression,
			vector <string> &argNames,
			vector <string> &refNames,
			vector <string> &refTypes,
			System *s,
			map <string,double> &parameter,
			TiXmlElement * pListOfObservables,
			map<string,int> &allowedStates,
			bool verbose,
			const string &tfunLocalCounter);

bool createLocalFunction(string name,
			string expression,
			vector <string> &argNames,
			vector <string> &refNames,
			vector <string> &refTypes,
			System *s,
			map <string,double> &parameter,
			TiXmlElement * pListOfObservables,
			map<string,int> &allowedStates,
			bool verbose);

bool createCompositeFunction(string name,
			string expression,
			vector <string> &argNames,
			vector <string> &refNames,
			vector <string> &refTypes,
			vector <string> &paramNames,
			System *s,
			map <string,double> &parameter,
			TiXmlElement * pListOfObservables,
			map<string,int> &allowedStates,
			bool verbose,
			const string &tfunLocalCounter = "");

bool createFunctionWithTfunCounter(string name,
		string expression,
		vector <string> &argNames,
		vector <string> &refNames,
		vector <string> &refTypes,
		System *s,
		map <string,double> &parameter,
		TiXmlElement * pListOfObservables,
		map<string,int> &allowedStates,
		bool verbose,
		const string &tfunLocalCounter)
{

	if(expression.size()==0) return true;

	vector <string> varRefNames;
	vector <string> varRefTypes;
	vector <string> paramNames;
	int otherFuncRefCounter=0;


	for(unsigned int rn=0; rn<refNames.size(); rn++) {
		if(refTypes.at(rn)=="Function") {
			otherFuncRefCounter++;
		} else if(refTypes.at(rn)=="Constant") {
			paramNames.push_back(refNames.at(rn));
		} else if(refTypes.at(rn)=="ConstantExpression") {
			paramNames.push_back(refNames.at(rn));
		} else {
			varRefNames.push_back(refNames.at(rn));
			varRefTypes.push_back(refTypes.at(rn));
		}
	}
	if (!argNames.empty() && otherFuncRefCounter == 0 && containsReactantCountCall(expression)) {
		otherFuncRefCounter = 1;
	}


	if(otherFuncRefCounter!=0 || argNames.size() > 1) {

		//Must be a composite function, so parse as such
		//cout<<"creating composite function\n";
		return createCompositeFunction(name, expression, argNames, refNames, refTypes, paramNames,
			s, parameter, pListOfObservables, allowedStates, verbose, tfunLocalCounter);
		//	exit(1);
	}
	else if(argNames.size()==0) //&& otherFuncRefCounter==0)
	{
		//must be a global function, as we have no arguments, so just create it
		//cout<<"creating global function\n";
		GlobalFunction *gf = new GlobalFunction(name, expression,
												varRefNames, varRefTypes, paramNames, s);
		if(!s->addGlobalFunction(gf)) {
			cerr<<"!!!Error:  Function name '"<<name<<"' has already been used.  You can't have two\n";
			cerr<<"functions with the same name, so I'll just stop now."<<endl;
			return false;
		}
		return true;
	}


//	if(expression.size()==0) {
//		cerr<<"!!!Error:  Local function named '"<<name<<"' has no Expression!\n";
//		return false;
//	}
	// else if(argNames.size()>0 && otherFuncRefCounter==0)
	//if we got here, we are creating a local function, so call the create local function function.
	//cout<<"creating local function"<<endl;
	return createLocalFunctionWithTfunCounter(name, expression,
			argNames, refNames, refTypes,
			s, parameter, pListOfObservables, allowedStates, verbose, tfunLocalCounter);
}

bool createFunction(string name,
		string expression,
		vector <string> &argNames,
		vector <string> &refNames,
		vector <string> &refTypes,
		System *s,
		map <string,double> &parameter,
		TiXmlElement * pListOfObservables,
		map<string,int> &allowedStates,
		bool verbose)
{
	return createFunctionWithTfunCounter(name, expression, argNames, refNames, refTypes,
		s, parameter, pListOfObservables, allowedStates, verbose, "");
}




bool createCompositeFunction(string name,
			string expression,
			vector <string> &argNames,
			vector <string> &refNames,
			vector <string> &refTypes,
			vector <string> &paramNames,
			System *s,
			map <string,double> &parameter,
			TiXmlElement * pListOfObservables,
			map<string,int> &allowedStates,
			bool verbose,
			const string &tfunLocalCounter)
{
//	cout<<"must be a composite function..."<<endl;

	vector <string> functionsCalled;
	for(unsigned int rn=0; rn<refNames.size(); rn++) {
		if(refTypes.at(rn)=="Function") {
			functionsCalled.push_back(refNames.at(rn));
			s->addFunctionReference(name, refNames.at(rn));
		}
	}

	// Lower observable references inside composite functions so mixed
	// local/composite definitions (e.g. h(x) = g(x) + 0.01*B_tot() or
	// f(x) = 0.1*reactant_1()*(1 + B_p(x))) work in XML mode as well.
	std::map<string, string> globalObsAliases;
	std::map<string, string> localObsWrappers;
	std::size_t aliasIdx = 1;
	auto uniqueFuncName = [&](const string &base) {
		string candidate = base;
		std::size_t suffix = 1;
		while (s->getGlobalFunctionByName(candidate) != NULL ||
		       s->getCompositeFunctionByName(candidate) != NULL ||
		       s->getLocalFunctionByName(candidate) != NULL) {
			candidate = base + "_" + NFutil::toString(static_cast<int>(suffix++));
		}
		return candidate;
	};

	for(unsigned int rn=0; rn<refNames.size(); rn++) {
		if(refTypes.at(rn)!="Observable" && refTypes.at(rn)!="MoleculeObservable" && refTypes.at(rn)!="SpeciesObservable") {
			continue;
		}
		const string &obsName = refNames.at(rn);
		for (string::size_type sPos = expression.find(obsName);
		     sPos != string::npos;
		     sPos = expression.find(obsName, sPos + 1)) {
			if (!isIdentifierBoundary(expression, sPos, obsName.size())) continue;
			string::size_type lookahead = sPos + obsName.size();
			while (lookahead < expression.size() &&
			       std::isspace(static_cast<unsigned char>(expression[lookahead]))) {
				++lookahead;
			}
			bool isScopedCall = false;
			string matchedArg;
			string::size_type closePar = string::npos;
			if (lookahead < expression.size() && expression[lookahead] == '(') {
				closePar = expression.find(')', lookahead);
				if (closePar != string::npos && closePar > lookahead) {
					const string inside = tfun_trim_copy(
						expression.substr(lookahead + 1, closePar - lookahead - 1));
					for (const string &argName : argNames) {
						if (inside == argName) {
							isScopedCall = true;
							matchedArg = argName;
							break;
						}
					}
				}
			}
			if (isScopedCall) {
				auto it = localObsWrappers.find(obsName);
				if (it == localObsWrappers.end()) {
					const string wrapperName = uniqueFuncName(
						"__bng3_composite_local_obs_" + name + "_" + obsName);
					vector<string> wArgs{"__arg"};
					vector<string> wRefs{obsName, "__arg"};
					vector<string> wTypes{"Observable", "Local"};
					if (obsName.size() < std::string("__arg").size()) {
						std::swap(wRefs[0], wRefs[1]);
						std::swap(wTypes[0], wTypes[1]);
					}
					if (!createLocalFunction(wrapperName, obsName + "(__arg)", wArgs,
					                         wRefs, wTypes, s, parameter,
					                         pListOfObservables, allowedStates, verbose)) {
						return false;
					}
					it = localObsWrappers.emplace(obsName, wrapperName).first;
					functionsCalled.push_back(wrapperName);
					s->addFunctionReference(name, wrapperName);
				}
				expression.replace(sPos, obsName.size(), it->second);
				sPos += it->second.size() - 1;
			} else {
				auto it = globalObsAliases.find(obsName);
				if (it == globalObsAliases.end()) {
					const string aliasName = uniqueFuncName(
						"__bng3_composite_obs_" + name + "_" +
						NFutil::toString(static_cast<int>(aliasIdx++)));
					vector<string> refs{obsName};
					vector<string> refTypesVec{"Observable"};
					vector<string> noParams;
					GlobalFunction *alias = new GlobalFunction(
						aliasName, obsName, refs, refTypesVec, noParams, s);
					if (!s->addGlobalFunction(alias)) {
						delete alias;
						return false;
					}
					it = globalObsAliases.emplace(obsName, aliasName).first;
					functionsCalled.push_back(aliasName);
					s->addFunctionReference(name, aliasName);
				}
				const string::size_type replaceLen =
					(lookahead < expression.size() && expression[lookahead] == '(' &&
					 closePar != string::npos &&
					 tfun_trim_copy(expression.substr(lookahead + 1, closePar - lookahead - 1)).empty())
						? (closePar - sPos + 1)
						: obsName.size();
				expression.replace(sPos, replaceLen, it->second);
				sPos += it->second.size() - 1;
			}
		}
	}


	if (!tfunLocalCounter.empty()) {
		string tfunObsName;
		int tfunArgIdx = -1;
		if (parseScopedCounterCall(tfunLocalCounter, argNames, tfunObsName, tfunArgIdx) &&
			localObsWrappers.find(tfunObsName) == localObsWrappers.end()) {
			const string wrapperName = uniqueFuncName(
				"__bng3_composite_local_obs_" + name + "_" + tfunObsName);
			vector<string> wArgs{"__arg"};
			vector<string> wRefs{tfunObsName, "__arg"};
			vector<string> wTypes{"Observable", "Local"};
			if (tfunObsName.size() < std::string("__arg").size()) {
				std::swap(wRefs[0], wRefs[1]);
				std::swap(wTypes[0], wTypes[1]);
			}
			if (!createLocalFunction(wrapperName, tfunObsName + "(__arg)", wArgs,
			                         wRefs, wTypes, s, parameter,
			                         pListOfObservables, allowedStates, verbose)) {
				return false;
			}
			localObsWrappers.emplace(tfunObsName, wrapperName);
			functionsCalled.push_back(wrapperName);
			s->addFunctionReference(name, wrapperName);
		}
	}

	CompositeFunction *cf = new CompositeFunction(s,name, expression,functionsCalled,argNames,paramNames);
	s->addCompositeFunction(cf);

	return true;
}






bool createLocalFunction(string name,
			string expression,
			vector <string> &argNames,
			vector <string> &refNames,
			vector <string> &refTypes,
			System *s,
			map <string,double> &parameter,
			TiXmlElement * pListOfObservables,
			map<string,int> &allowedStates,
			bool verbose)
{
	return createLocalFunctionWithTfunCounter(name, expression, argNames, refNames, refTypes,
		s, parameter, pListOfObservables, allowedStates, verbose, "");
}

bool createLocalFunctionWithTfunCounter(string name,
			string expression,
			vector <string> &argNames,
			vector <string> &refNames,
			vector <string> &refTypes,
			System *s,
			map <string,double>& /*parameter*/,
			TiXmlElement* /*pListOfObservables*/,
			map<string,int>& /*allowedStates*/,
			bool /*verbose*/,
			const string &tfunLocalCounter)
{

	//////////////////////////////////////////////////////////////////////
	//////////////////////////////////////////////////////////////////////

//	cout<<"must be a local function..."<<endl;

	//Remember the original expression (useful for outputting)
	string originalExpression = expression;

	// First, extract out the parameter constants we will use, and make sure
	// that this isn't just a function reference to a local function...
	vector <string> paramNames;
	int otherFuncRefCounter=0;
	for(unsigned int rn=0; rn<refNames.size(); rn++) {
		if(refTypes.at(rn)=="Function") {
			otherFuncRefCounter++;
		} else if(refTypes.at(rn)=="Constant") {
			paramNames.push_back(refNames.at(rn));
		} else if(refTypes.at(rn)=="ConstantExpression") {
			paramNames.push_back(refNames.at(rn));
		}
	}

	if(otherFuncRefCounter==1) {
		//handle the function reference...
		cout<<"local function has an reference to another function!"<<endl;
		cout<<"you should have created this with a composite function constructor!"<<endl;
		return false;
	}
	if(otherFuncRefCounter!=0) {
		cerr<<"!!!Error:  Functions can reference at most one other function!  Quitting."<<endl;
		return false;
	}


	//some vectors to store results
	vector <string> obsUsedName;
	vector <string> obsUsedExpressionRef;
	vector <int> obsUsedScope;
	vector <bool> markForRemoval;

	//First, figure out the scope of the observables that we
	//referenced in the function.  This requires the following annoying
	//set of nested loops:
	for(unsigned int rn=0; rn<refNames.size(); rn++) {
		if(refTypes.at(rn)=="Observable" || refTypes.at(rn)=="MoleculeObservable" || refTypes.at(rn)=="SpeciesObservable") {
			string::size_type sPos=expression.find(refNames.at(rn));
			for( ; sPos!=string::npos; sPos=expression.find(refNames.at(rn),sPos+1)) {

				//first, add this reference to our vector lists
				obsUsedName.push_back(refNames.at(rn));
				obsUsedExpressionRef.push_back(refNames.at(rn));
				obsUsedScope.push_back(-1); //assume global scope (with -1) until we discover otherwise
				markForRemoval.push_back(false); //assume that we aren't removing this guy, yet

				//Now, go about finding the scope by finding the next enclosing parentheses...
				string::size_type openPar = expression.find_first_of('(',sPos);
				string::size_type closePar = expression.find_first_of(')',sPos);
				if(openPar!=string::npos && closePar!=string::npos) {
					if(closePar>openPar) { //if we got here, we found a valid parenthesis to look at

						string possibleArg = expression.substr(openPar+1,closePar-openPar-1);
						NFutil::trim(possibleArg);

						for(unsigned int aIndex=0; aIndex<argNames.size(); aIndex++) {
							if(argNames.at(aIndex)==possibleArg) {
								//hurah!  we found the local scope of this guy

								//Now we have to gently excise the reference, and replace it with
								//a marker so we can uniquely identify it later...
								int lastIndex = static_cast<int>(obsUsedExpressionRef.size());
								string identifier = "_"+NFutil::toString(lastIndex);
								expression.replace(openPar,closePar-openPar+1,identifier);
								obsUsedExpressionRef.pop_back();
								obsUsedExpressionRef.push_back(obsUsedName.at(lastIndex-1)+identifier);

								obsUsedScope.pop_back();
								obsUsedScope.push_back(aIndex);
								break; //break cause we're done with this scope...
							}
						}
					}
				} //end if statement to find open and closed parentheses
			}//end for loop over sPos
		}
	} //end loop over the possible references

	if (!tfunLocalCounter.empty()) {
		string tfunObsName;
		int tfunScope = -1;
		if (parseScopedCounterCall(tfunLocalCounter, argNames, tfunObsName, tfunScope)) {
			bool alreadyPresent = false;
			for (size_t i = 0; i < obsUsedName.size(); ++i) {
				if (obsUsedName[i] == tfunObsName && obsUsedScope[i] == tfunScope) {
					alreadyPresent = true;
					break;
				}
			}
			if (!alreadyPresent) {
				const string identifier = "_" + NFutil::toString(static_cast<int>(obsUsedExpressionRef.size() + 1));
				obsUsedName.push_back(tfunObsName);
				obsUsedExpressionRef.push_back(tfunObsName + identifier);
				obsUsedScope.push_back(tfunScope);
				markForRemoval.push_back(false);
			}
		}
	}


	//as an optimization, certain observables may be used in more than one position
    //with the same scope.  The loops above uniquely identified each instance of each
	//reference - but that means that the function will evaluate separately each
	//instance found in the expression.  If we have the same reference with the same
	//scope, then we can reduce by renaming them as a single reference.

	//so we loop over each used reference...
	for(unsigned int i=0; i<obsUsedExpressionRef.size(); i++) {

		//compare this reference to each of the other used references...
		for(unsigned int j=i+1; j<obsUsedExpressionRef.size(); j++) {

			//If we are already removing element j, then we already found it
			//and replaced it, so we can stop.
			if(markForRemoval.at(j)) continue;

			//cout<<"comparing: "<<obsUsedExpressionRef.at(i)<<" to "<< obsUsedExpressionRef.at(j)<<endl;
			if(obsUsedName.at(i)==obsUsedName.at(j)) {
				if(obsUsedScope.at(i)==obsUsedScope.at(j)) {
					//find it in the expression, replace it with the original, and mark it for removal
					string::size_type refPos =expression.find(obsUsedExpressionRef.at(j));
					expression.replace(refPos, obsUsedExpressionRef.at(j).size(),obsUsedExpressionRef.at(i));
					markForRemoval.at(j)=true;
				}
			}
		}
	}

	////////////////////
	// almost there...

	//Final vectors for storing the list after the removal (it is easier to just copy
	//than risk errors on indexing when we are removing from the original...)
	vector <string> finalObsUsedExpressionRef;
	vector <string> finalObsUsedName;
	vector <int> finalObsUsedScope;
	vector <Observable *> finalLocalObservables;
	//Fill the final vectors
	for(unsigned int i=0; i<obsUsedExpressionRef.size(); i++) {
		if(!markForRemoval.at(i)) {
			finalObsUsedExpressionRef.push_back(obsUsedExpressionRef.at(i));
			finalObsUsedName.push_back(obsUsedName.at(i));
			finalObsUsedScope.push_back(obsUsedScope.at(i));
			finalLocalObservables.push_back(nullptr);
		}
	}

	//A local function may also read a system observable outside its argument.
	//The per-molecule cached value is refreshed whenever a global observable
	//it reads changes (see LocalFunction::refreshTypeIIValues and
	//System::refreshDirtyGlobalLocalFunctions), so it no longer goes stale
	//(ruleworld/nfsim#104).

	//now from the list of observable names, we have to go back and
	//actually create new observables for these things, by cloning existing
	//observables.  So we'll do that here.
	for(unsigned int i=0; i<finalObsUsedName.size(); i++) {
		if(finalObsUsedScope.at(i)!=-1) {
			Observable *systemObs=s->getObservableByName(finalObsUsedName.at(i));
			if(systemObs==nullptr) {
				cout.flush();
				cerr<<"Error!! unable to create local function '"<<name<<"' because the reference to\n";
				cerr<<"observable named: '"<<finalObsUsedName.at(i)<<"' was not found."<<endl;
				return false;
			}

			finalLocalObservables.at(i) = systemObs->clone();
		}
	}

//  DEPRECATED - original version for matching up observables, now handled by cloning existing ones
//	//now from the list of observable names, we have to go back and
//	//actually create observables for these things.  So we'll do that here
//	try {
//		TiXmlElement *pObs;
//		for ( pObs = pListOfObservables->FirstChildElement("Observable");
//			pObs != 0; pObs = pObs->NextSiblingElement("Observable")) {
//
//			string observableId="", observableName="", observableType="";
//			if(!pObs->Attribute("id") || !pObs->Attribute("name") || !pObs->Attribute("type")) {
//				cerr<<"Observable tag without a valid 'id' attribute.  Quiting"<<endl;
//				return false;
//			} else {
//				observableId = pObs->Attribute("id");
//				observableName = pObs->Attribute("name");
//				observableType = pObs->Attribute("type");
//			}
//
//			for(unsigned int i=0; i<finalObsUsedExpressionRef.size(); i++) {
//				if(observableName==finalObsUsedName.at(i)) {
//					if(finalObsUsedScope.at(i)!=-1) {
//
//						Observable *systemObs=s->getObservableByName(observableName);
//						if(systemObs==0) {
//							cerr<<"Observable in local function "<<name<<" was not found."<<endl;
//							return false;
//						}
//
//						finalLocalObservables.at(i) = systemObs->clone();
////						if(observableType.compare("Molecules")==0) {
////							cout<<"In local function!!!  Creating an observable!!"<<endl;
////							vector <TemplateMolecule *> tmList;
////							readObservableForTemplateMolecules(pObs,observableName,tmList,
////									s,parameter,allowedStates,false);
////						} else if()
////
//
////						TemplateMolecule *tempmol = 0;
////						if(!readObservable(pObs,observableName,tempmol,
////								s,parameter, allowedStates,false)) {
////							return false;
////						}
////						if(tempmol!=0) {
////							Observable *o  = new Observable(observableName.c_str(),tempmol);
////							finalLocalObservables.at(i)=o;
////							// WE DO NOT ADD THIS OBSERVABLE TO THE MOLECULE HERE!!
////						}
//					}
//					break;
//				}
//			}
//		}
//
//	} catch (...) {
//		//oh no, what happened this time?
//		cout<<"Caught an unexpected error when creating observables for this local function."<<endl;
//		return false;
//	}
//
//
//	//make sure everything went as planned
//	for(unsigned int i=0; i<finalObsUsedExpressionRef.size(); i++) {
//		if(finalObsUsedScope.at(i)!=-1) {
//			if(finalLocalObservables.at(i)==0) {
//				cout<<"Error!! unable to create local function because the reference to\n";
//				cout<<"observable named: '"<<finalObsUsedName.at(i)<<"' was not found."<<endl;
//				return false;
//			}
//		}
//	}
//  END DEPRECATED CODE






	//Ah.  and so we get here.  We now have:
	// 1) original functional expression (originalExpression)
	// 2) new revised functional expression with scope notation removed (expression)
	// 3) a list of each observable referenced and its referenced name (finalObsUsedExpressionRef)
	// 4) a list of what observables those references depend on (finalObsUsedName)
	// 5) a list of the scope of each of those references (finalObsUsedScope)
	// 6) the original list of arguments (argNames)
	// 7) the reduced list of parameter constants (paramNames)

	//so we can finally create our local function...

	LocalFunction * lf = new LocalFunction(s,name,
						originalExpression, expression,
						argNames,
						finalObsUsedExpressionRef,finalObsUsedName,finalLocalObservables,finalObsUsedScope,
						paramNames);
	s->addLocalFunction(lf);
	//cout<<"was added fine."<<endl;
	return true;
}















////  New Function Parser
bool NFinput::initFunctions(
	TiXmlElement * pListOfFunctions,
	System * system,
	map <string,double> &parameter,
	TiXmlElement * pListOfObservables,
	map<string,int> &allowedStates,
	bool verbose)
{
	try {
		vector <string> argNames;
		vector <string> refNames;
		vector <string> refTypes;
		vector <string> refNamesSorted;
		vector <string> refTypesSorted;

		//Loop through the Function tags...
		TiXmlElement *pFunction;
		for ( pFunction = pListOfFunctions->FirstChildElement("Function"); pFunction != nullptr; pFunction = pFunction->NextSiblingElement("Function"))
		{
			//Check if MoleculeType tag has a name...
			if(!pFunction->Attribute("id")) {
				cerr<<"!!!Error:  Function tag must contain the id attribute.  Quitting."<<endl;
				return false;
			}

			//Read in the Function Name
			string funcName = pFunction->Attribute("id");
			if(verbose) cout<<"\t\tReading Function: "+funcName+"(";


			//Get the list of arguments for this function
			TiXmlElement *pListOfArgs = pFunction->FirstChildElement("ListOfArguments");
			if(pListOfArgs) {
				//Loop through each argument
				TiXmlElement *pArg; bool firstArg = true;
				for ( pArg = pListOfArgs->FirstChildElement("Argument"); pArg != nullptr; pArg = pArg->NextSiblingElement("Argument"))
				{
					if(verbose && !firstArg) cout<<", ";
					firstArg=false;
					//Check again for errors by making sure the argument has a name
					string argName;
					if(!pArg->Attribute("id")) {
						if(verbose) cout<<" ?? ...\n";
						cerr<<"!!!Error:  Argument tag in Function: '" + funcName + "' must contain the id attribute.  Quitting."<<endl;
						return false;
					}

					argName = pArg->Attribute("id");
					argNames.push_back(argName);
					if(verbose) cout<<argName;
				}
			}
			if(verbose) cout<<")"<<endl;

			//Read in the actual function definition
			string funcExpression = "";
			TiXmlElement *pExpression = pFunction->FirstChildElement("Expression");
			if(pExpression) {
				if(!pExpression->GetText()) {
					if(funcName.substr(0,9).compare("reactant_")!=0) {
						cout<<"\n!!!Warning:  Expression tag for function "+funcName +" does not exist!  Function will not be generated."<<endl;
					}
					continue;
					//return false;
				}
				funcExpression = pExpression->GetText();
				if(verbose) cout<<"\t\t\t = "<<funcExpression<<endl;
			} else {
				cout<<"\n!!!Warning:  Expression tag for a function does not exist!  Function will not be generated."<<endl;
				continue;
				//return false;
			}

			//Get the list of References
			TiXmlElement *pListOfRefs = pFunction->FirstChildElement("ListOfReferences");
			if(pListOfRefs) {

				//Loop through each reference
				TiXmlElement *pRef;
				for ( pRef = pListOfRefs->FirstChildElement("Reference"); pRef != nullptr; pRef = pRef->NextSiblingElement("Reference"))
				{
					//Check again for errors by making sure the parameter has a name
					if(!pRef->Attribute("name")) {
						cerr<<"!!!Error:  Reference tag in Function: '" + funcName + "' must contain a proper id.  Quitting."<<endl;
						return false;
					} else if(!pRef->Attribute("type")) {
						cerr<<"!!!Error:  Reference tag in Function: '" + funcName + "' must contain a proper type.  Quitting."<<endl;
						return false;
					}

					string refName = pRef->Attribute("name");
					string refType = pRef->Attribute("type");

					if(verbose) cout<<"\t\t\t\tReference: "+refType+" "+refName<<endl;

					refNames.push_back(refName);
					refTypes.push_back(refType);
				}
			}


			// simple sort to order the elements, so that overlapping names do not
			// get parsed wrong when interpreting the functions.
			while(refNames.size()>0)
			{
				unsigned int maxLength = 0;
				int maxIndex = 0;
				string maxName = "";
				string maxType = "";

				for(unsigned int k=0; k<refNames.size(); k++)
				{
					if(refNames.at(k).length()>maxLength) {
						maxName = refNames.at(k);
						maxType = refTypes.at(k);
						maxIndex = k;
						maxLength = static_cast<unsigned int>(refNames.at(k).length());
					}
				}

				// pop off the max value
				refNames.at(maxIndex) = refNames.at(refNames.size()-1);
				refTypes.at(maxIndex) = refTypes.at(refTypes.size()-1);
				refNames.pop_back();
				refTypes.pop_back();

				// add it to the sorted list
				refNamesSorted.push_back(maxName);
				refTypesSorted.push_back(maxType);
			}



			string tfunLocalCounter;
			if (pFunction->Attribute("type") &&
			    string(pFunction->Attribute("type")) == "TFUN" &&
			    pFunction->Attribute("ctrName")) {
				const string rawCtr = tfun_trim_copy(pFunction->Attribute("ctrName"));
				string scopedObs;
				int scopedIdx = -1;
				if (parseScopedCounterCall(rawCtr, argNames, scopedObs, scopedIdx)) {
					tfunLocalCounter = rawCtr;
				}
			}

			//Here we actually generate the function or the function generator
			if(!createFunctionWithTfunCounter(funcName,
					funcExpression,
					argNames,
					refNamesSorted,
					refTypesSorted,
					system,
					parameter,
					pListOfObservables,
					allowedStates,
					verbose,
					tfunLocalCounter)) {
				return false;
			}

			// Hook up time reference if any
			bool hasTimeRef = false;
			for(unsigned int i=0; i<refTypesSorted.size(); i++) {
				if(refTypesSorted.at(i) == "Time") {
					hasTimeRef = true;
					break;
				}
			}
			const bool isTfunFunction =
				pFunction->Attribute("type") && string(pFunction->Attribute("type")) == "TFUN";
			if (hasTimeRef) {
				GlobalFunction *gf = system->getGlobalFunctionByName(funcName);
				if (gf) {
					gf->addSystemPointer(system);
				} else {
					CompositeFunction *cf = system->getCompositeFunctionByName(funcName);
					if (cf) {
						cf->addSystemPointer(system);
					} else {
						LocalFunction *lf = system->getLocalFunctionByName(funcName);
						if (lf) lf->setTimeDependent(true);
					}
				}
				// A pure TFUN indexed by time registers its exact breakpoints
				// and step/linear smoothness via addTimeTable() below; do not
				// force piecewise-constant step tables into continuous quadrature.
				system->setHasTimeDependentFunctions(true, isTfunFunction);
			}

			// AS-2021
			// check to see if it has a type and if yes, if it's of type TFUN
			if(pFunction->Attribute("type")) {
				string funcType = pFunction->Attribute("type");
				if (funcType == "TFUN") {
					const string tfunPlaceholder = "__TFUN_VAL__";
					const string legacyTfunPlaceholder = "__TFUN__VAL__";
					const bool hasNewPlaceholder = (funcExpression.find(tfunPlaceholder) != string::npos);
					const bool hasLegacyPlaceholder = (funcExpression.find(legacyTfunPlaceholder) != string::npos);
					string activePlaceholder;
					string ctrName;
					string ctrType;
					string mode;
					string method;
					string filePath;
					string xDataCsv;
					string yDataCsv;
					vector<double> inlineXs;
					vector<double> inlineYs;
					string csvError;

					if (hasNewPlaceholder && hasLegacyPlaceholder) {
						cerr<<"!!!Error:  TFUN function "<<funcName
						    <<" cannot mix "<<tfunPlaceholder<<" and "<<legacyTfunPlaceholder
						    <<" in the same expression.  Quitting."<<endl;
						return false;
					}
					if (!hasNewPlaceholder && !hasLegacyPlaceholder) {
						cerr<<"!!!Error:  TFUN function "<<funcName
						    <<" expression must contain "<<tfunPlaceholder
						    <<" or "<<legacyTfunPlaceholder<<".  Quitting."<<endl;
						return false;
					}
					activePlaceholder = hasNewPlaceholder ? tfunPlaceholder : legacyTfunPlaceholder;

					if (!pFunction->Attribute("ctrName")) {
						cerr<<"!!!Error:  Can't find counter name for TFUN function "<<funcName<<".  Quitting."<<endl;
						return false;
					}
					ctrName = tfun_trim_copy(pFunction->Attribute("ctrName"));
					if (ctrName.empty()) {
						cerr<<"!!!Error:  TFUN function "<<funcName<<" has empty ctrName.  Quitting."<<endl;
						return false;
					}

					if (pFunction->Attribute("mode")) {
						mode = tfun_to_lower_copy(tfun_trim_copy(pFunction->Attribute("mode")));
					}
					if (pFunction->Attribute("method")) {
						method = tfun_to_lower_copy(tfun_trim_copy(pFunction->Attribute("method")));
					}
					if (method.empty()) {
						method = (activePlaceholder == legacyTfunPlaceholder) ? "step" : "linear";
					}
					if (method != "linear" && method != "step") {
						cerr<<"!!!Error:  TFUN function "<<funcName<<" has unsupported method '"<<method
						    <<"'. Expected linear or step.  Quitting."<<endl;
						return false;
					}

					bool hasFile = pFunction->Attribute("file");
					bool hasXData = pFunction->Attribute("xData");
					bool hasYData = pFunction->Attribute("yData");

					if (hasFile) filePath = tfun_trim_copy(pFunction->Attribute("file"));
					if (hasXData) xDataCsv = pFunction->Attribute("xData");
					if (hasYData) yDataCsv = pFunction->Attribute("yData");

					if (mode.empty() && hasFile && (hasXData || hasYData)) {
						cerr<<"!!!Error:  TFUN function "<<funcName
						    <<" specifies both file and inline data attributes without an explicit mode.  Quitting."<<endl;
						return false;
					}
					if (mode.empty()) {
						if (hasXData || hasYData) mode = "inline";
						else if (hasFile) mode = "file";
					}

					if (mode != "file" && mode != "inline") {
						cerr<<"!!!Error:  TFUN function "<<funcName<<" has invalid mode '"<<mode
						    <<"'. Expected file or inline.  Quitting."<<endl;
						return false;
					}
					if (mode == "file" && (!hasFile || filePath.empty())) {
						cerr<<"!!!Error:  TFUN function "<<funcName
						    <<" in file mode requires non-empty file attribute.  Quitting."<<endl;
						return false;
					}
					if (mode == "file" && (hasXData || hasYData)) {
						cerr<<"!!!Error:  TFUN function "<<funcName
						    <<" in file mode cannot include xData/yData attributes.  Quitting."<<endl;
						return false;
					}
					if (mode == "inline") {
						if (hasFile) {
							cerr<<"!!!Error:  TFUN function "<<funcName
							    <<" in inline mode cannot include file attribute.  Quitting."<<endl;
							return false;
						}
						if (!hasXData || !hasYData) {
							cerr<<"!!!Error:  TFUN function "<<funcName
							    <<" in inline mode requires both xData and yData.  Quitting."<<endl;
							return false;
						}
						if (!tfun_parse_csv_numbers(xDataCsv, inlineXs, csvError)) {
							cerr<<"!!!Error:  TFUN function "<<funcName
							    <<" invalid xData ("<<csvError<<").  Quitting."<<endl;
							return false;
						}
						if (!tfun_parse_csv_numbers(yDataCsv, inlineYs, csvError)) {
							cerr<<"!!!Error:  TFUN function "<<funcName
							    <<" invalid yData ("<<csvError<<").  Quitting."<<endl;
							return false;
						}
						if (inlineXs.size() != inlineYs.size()) {
							cerr<<"!!!Error:  TFUN function "<<funcName<<" has mismatched xData/yData lengths ("
							    <<inlineXs.size()<<" vs "<<inlineYs.size()<<").  Quitting."<<endl;
							return false;
						}
						if (inlineXs.size() < 2) {
							cerr<<"!!!Error:  TFUN function "<<funcName<<" requires at least 2 inline rows.  Quitting."<<endl;
							return false;
						}
						for (size_t i = 1; i < inlineXs.size(); ++i) {
							if (!(inlineXs[i] > inlineXs[i - 1])) {
								cerr<<"!!!Error:  TFUN function "<<funcName
								    <<" xData must be strictly increasing.  Quitting."<<endl;
								return false;
							}
						}
					}

					string scopedObsName;
					int scopedArgIdx = -1;
					if (parseScopedCounterCall(ctrName, argNames, scopedObsName, scopedArgIdx)) {
						ctrType = "LocalObservable";
					} else if (tfun_is_time_name(ctrName)) {
						ctrType = "Time";
					} else {
						for (unsigned int r = 0; r < refNamesSorted.size(); ++r) {
							if (refNamesSorted.at(r) != ctrName) continue;
							string refType = refTypesSorted.at(r);
							if (refType == "Observable") ctrType = "Observable";
							else if (refType == "Function") ctrType = "Function";
							else if (refType == "Constant" || refType == "ConstantExpression") ctrType = "Parameter";
							break;
						}
					}

					if (ctrType.empty()) {
						if (parameter.find(ctrName) != parameter.end()) {
							ctrType = "Parameter";
						} else if (system->getGlobalFunctionByName(ctrName) != NULL) {
							ctrType = "Function";
						} else if (system->getObservableByName(ctrName) != NULL) {
							ctrType = "Observable";
						}
					}
					if (ctrType.empty()) {
						cerr<<"!!!Error:  TFUN function "<<funcName<<" has unsupported ctrName '"<<ctrName
						    <<"' (expected time/t, parameter, observable, or function).  Quitting."<<endl;
						return false;
					}

					GlobalFunction *gf = system->getGlobalFunctionByName(funcName);
					CompositeFunction *cf = system->getCompositeFunctionByName(funcName);
					LocalFunction *lf = system->getLocalFunctionByName(funcName);
					if (!gf && !cf && !lf) {
						cerr<<"!!!Error:  Could not find created TFUN function object '"<<funcName<<"'.  Quitting."<<endl;
						return false;
					}

					if (gf) {
						if (mode == "file") gf->enableFileDependency(filePath, method);
						else gf->enableInlineDependency(inlineXs, inlineYs, method);
						gf->setCtrName(activePlaceholder);
					}
					if (cf) {
						if (mode == "file") cf->enableFileDependency(filePath, method);
						else cf->enableInlineDependency(inlineXs, inlineYs, method);
						cf->setCtrName(activePlaceholder);
					}
					if (lf) {
						if (mode == "file") lf->enableFileDependency(filePath, method);
						else lf->enableInlineDependency(inlineXs, inlineYs, method);
						lf->setCtrName(activePlaceholder);
					}

					if (ctrType == "LocalObservable") {
						Observable *obs = system->getObservableByName(scopedObsName);
						bool bound = false;
						if (obs && lf) {
							bound = lf->setCounterFromLocalObservable(scopedObsName, scopedArgIdx);
						} else if (obs && cf) {
							const string wrapperPrefix =
								"__bng3_composite_local_obs_" + funcName + "_" + scopedObsName;
							for (int fi = 0; fi < cf->getNumOfFunctions(); ++fi) {
								const string cand = cf->getFunctionName(fi);
								if (cand.rfind(wrapperPrefix, 0) == 0 &&
									system->getLocalFunctionByName(cand) != nullptr) {
									cf->setCounterFromLocalFunction(cand, scopedArgIdx);
									bound = true;
									break;
								}
							}
						}
						if (!bound) {
							cerr<<"!!!Error:  TFUN function "<<funcName<<" local observable counter '"<<ctrName
							    <<"' could not be bound.  Quitting."<<endl;
							return false;
						}
					} else if (ctrType == "Observable") {
						Observable *obs = system->getObservableByName(ctrName);
						if (!obs) {
							cerr<<"!!!Error:  TFUN function "<<funcName<<" observable counter '"<<ctrName
							    <<"' was not found.  Quitting."<<endl;
							return false;
						}
						if (gf) obs->addReferenceToGlobalFunction(gf);
						if (cf) obs->addReferenceToCompositeFunction(cf);
						if (lf) {
							lf->setCounterFromObservable(obs);
						}
					} else if (ctrType == "Time") {
						if (gf) gf->setCounterFromTime(system);
						if (cf) cf->setCounterFromTime(system);
						if (lf) {
							lf->setCounterFromTime(system);
							lf->setTimeDependent(true);
						}
						system->setHasTimeDependentFunctions(true, /*timeTableOnly=*/true);
						// Its breakpoints are where a rate law that reads it changes (#142).
						const vector<double> &tfunXs = gf ? gf->getTfunXs() : (cf ? cf->getTfunXs() : lf->getTfunXs());
						system->addTimeTable(funcName, tfunXs, method == "linear");
					} else if (ctrType == "Parameter") {
						if (gf) gf->setCounterFromParameter(system, ctrName);
						if (cf) cf->setCounterFromParameter(system, ctrName);
						if (lf) lf->setCounterFromParameter(system, ctrName);
					} else if (ctrType == "Function") {
						GlobalFunction *ctrFunc = system->getGlobalFunctionByName(ctrName);
						if (!ctrFunc) {
							cerr<<"!!!Error:  TFUN function "<<funcName<<" counter function '"<<ctrName
							    <<"' was not found.  Quitting."<<endl;
							return false;
						}
						if (!cf) {
							cerr<<"!!!Error:  TFUN function "<<funcName
							    <<" with function counter requires composite-function form.  Quitting."<<endl;
							return false;
						}
						cf->addFunctionPointer(ctrFunc);
					}
				}
			}
			// AS-2021

			//And here we clear our arrays
			argNames.clear();
			refNames.clear();
			refTypes.clear();
			refNamesSorted.clear();
			refTypesSorted.clear();
		}



		//Once we've read in all the functions, we should take care of finalizing
		//the composite functions so they properly reference the other functions
		system->finalizeCompositeFunctions();
	//	cout<<"done reading functions!"<<endl;

		//Getting here means we read everything we could successfully
		return true;
	} catch (const std::exception &e) {
		cerr<<"Error reading the functions: "<<e.what()<<endl;
		return false;
	} catch (...) {
		//Uh oh! we got some unknown exception thrown, so we must abort!
		cerr<<"I caught some unknown error when I was trying to parse out a function.\n";
		cerr<<"I'm at a loss for words right now, so you're on you're own."<<endl;
		return false;
	}
}










//////  Original Function Parser
//bool NFinput::initGlobalFunctions(
//	TiXmlElement * pListOfFunctions,
//	System * system,
//	map <string,double> &parameter,
//	bool verbose)
//{
//	try {
//		vector <string> argNames;
//		vector <string> argTypes;
//		vector <string> paramNames;
//		vector <double> paramValues;
//
//		//Loop through the Function tags...
//		TiXmlElement *pFunction;
//		for ( pFunction = pListOfFunctions->FirstChildElement("Function"); pFunction != 0; pFunction = pFunction->NextSiblingElement("Function"))
//		{
//			//Check if MoleculeType tag has a name...
//			if(!pFunction->Attribute("id")) {
//				cerr<<"!!!Error:  Function tag must contain the id attribute.  Quitting."<<endl;
//				return false;
//			}
//
//			//Read in the Function Name
//			string funcName = pFunction->Attribute("id");
//			if(verbose) cout<<"\t\tReading and Creating Function: "+funcName+"(";
//
//
//			//Get the list of arguments for this function
//			TiXmlElement *pListOfArgs = pFunction->FirstChildElement("ListOfArgs");
//			if(pListOfArgs) {
//				//Loop through each arguement
//				TiXmlElement *pArg; bool firstArg = true;
//				for ( pArg = pListOfArgs->FirstChildElement("Arg"); pArg != 0; pArg = pArg->NextSiblingElement("Arg"))
//				{
//					if(verbose && !firstArg) cout<<", ";
//					firstArg=false;
//					//Check again for errors by making sure the argument has a name
//					string argName, argType;
//					if(!pArg->Attribute("id") || !pArg->Attribute("name") || !pArg->Attribute("type")) {
//						if(verbose) cout<<" ?? ...\n";
//						cerr<<"!!!Error:  Arg tag in Function: '" + funcName + "' must contain the all attributes including id, name, and type.  Quitting."<<endl;
//						return false;
//					}
//
//					argName = pArg->Attribute("name");
//					argType = pArg->Attribute("type");
//					argNames.push_back(argName);
//					argTypes.push_back(argType);
//
//					if(verbose) cout<<argName;
//				}
//			}
//			if(verbose) cout<<")"<<endl;
//
//
//			//Get the list of Parameter Constants for this function
//			TiXmlElement *pListOfParamConst = pFunction->FirstChildElement("ListOfParameterConstants");
//			if(pListOfParamConst) {
//
//				//Loop through each arguement
//				TiXmlElement *pParamConst;
//				for ( pParamConst = pListOfParamConst->FirstChildElement("ParameterConstant"); pParamConst != 0; pParamConst = pParamConst->NextSiblingElement("ParameterConstant"))
//				{
//					//Check again for errors by making sure the parameter has a name
//					if(!pParamConst->Attribute("id")) {
//						cerr<<"!!!Error:  ParameterConstant tag in Function: '" + funcName + "' must contain a proper id.  Quitting."<<endl;
//						return false;
//					}
//
//					string paramName = pParamConst->Attribute("id");
//					if(parameter.find(paramName)==parameter.end()) {
//						cerr<<"Could not find parameter constant: "<<paramName<<" when creating function "<<funcName<<". Quitting"<<endl;
//						return false;
//					}
//					paramNames.push_back(paramName);
//					paramValues.push_back(parameter.find(paramName)->second);
//				}
//			}
//
//
//			//Read in the actual function definition
//			TiXmlElement *pDefinition = pFunction->FirstChildElement("Definition");
//			if(pDefinition) {
//				if(!pDefinition->GetText()) {
//					cerr<<"!!!Error:  Definition tag must actually contain a string for the function.  Quitting."<<endl;
//										return false;
//				}
//				string functionDefintion = pDefinition->GetText();
//				GlobalFunction *gf = new GlobalFunction(funcName, functionDefintion, argNames, argTypes, paramNames, paramValues);
//				if(!system->addGlobalFunction(gf)) {
//					cerr<<"!!!Error:  Function name '"<<funcName<<"' has already been used.  You can't have two\n";
//					cerr<<"functions with the same name, so I'll just stop now."<<endl;
//					return false;
//				}
//				if(verbose) cout<<"\t\t\t= "<<functionDefintion<<endl;
//			} else {
//				cerr<<"!!!Error:  Definition tag for a function must exist!  Quitting."<<endl;
//				return false;
//			}
//
//			argNames.clear();
//			argTypes.clear();
//			paramNames.clear();
//			paramValues.clear();
//		}
//
//
//
//		cout<<"done reading functions!"<<endl;
//		exit(0);
//		//Getting here means we read everything we could successfully
//		return true;
//	} catch (...) {
//		//Uh oh! we got some unknown exception thrown, so we must abort!
//		cerr<<"I caught some unknown error when I was trying to parse out a Global Function.\n";
//		cerr<<"I'm at a loss for words right now, so you're on you're own."<<endl;
//		return false;
//	}
//}
