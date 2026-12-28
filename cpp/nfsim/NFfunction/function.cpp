#include "NFfunction.hh"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <cctype>
#include <set>


using namespace std;
using namespace NFcore;
using namespace mu;

namespace {

// ExprTk receives references as variables.  BNG-XML and the AST retain the
// source spelling `observable()`/`time()`, so normalize only exact
// zero-argument calls.  Token-aware scanning keeps names such as `tanh`
// untouched and avoids rewriting calls that have real arguments.
std::string normalizeZeroArgumentCalls(
	const std::string& expression, const std::set<std::string>& callNames) {
	std::string normalized;
	normalized.reserve(expression.size());
	std::size_t index = 0;
	while (index < expression.size()) {
		const unsigned char first = static_cast<unsigned char>(expression[index]);
		if (std::isalpha(first) || expression[index] == '_') {
			const std::size_t start = index++;
			while (index < expression.size()) {
				const unsigned char current = static_cast<unsigned char>(expression[index]);
				if (!std::isalnum(current) && expression[index] != '_') break;
				++index;
			}
			const std::string token = expression.substr(start, index - start);
			std::size_t lookahead = index;
			while (lookahead < expression.size() &&
				   std::isspace(static_cast<unsigned char>(expression[lookahead]))) {
				++lookahead;
			}
			if (callNames.count(token) != 0 && lookahead < expression.size() &&
				expression[lookahead] == '(') {
				std::size_t close = lookahead + 1;
				while (close < expression.size() &&
					   std::isspace(static_cast<unsigned char>(expression[close]))) {
					++close;
				}
				if (close < expression.size() && expression[close] == ')') {
					normalized += token;
					index = close + 1;
					continue;
				}
			}
			normalized.append(expression, start, index - start);
			continue;
		}
		normalized.push_back(expression[index++]);
	}
	return normalized;
}

} // namespace

double tfun_interpolate_value(
	const vector<double> &xs,
	const vector<double> &ys,
	const string &method,
	double x)
{
	const size_t n = std::min(xs.size(), ys.size());
	if (n == 0) return 0.0;
	if (std::isnan(x)) return std::numeric_limits<double>::quiet_NaN();
	if (n == 1) return ys.front();

	const auto linearInterpolate = [](double q, double x0, double x1, double y0, double y1) {
		if (x1 == x0) return y1;
		if (q == x0) return y0;
		if (q == x1) return y1;
		if (y0 == y1) return y0;
		const double span = x1 - x0;
		double alpha = 0.0;
		if (std::isfinite(span)) {
			alpha = (q - x0) / span;
		} else {
			const double halfSpan = 0.5 * x1 - 0.5 * x0;
			alpha = (0.5 * q - 0.5 * x0) / halfSpan;
		}
		if (alpha <= 0.0) return y0;
		if (alpha >= 1.0) return y1;
		return (1.0 - alpha) * y0 + alpha * y1;
	};

	// Determine table direction from endpoints rather than xs[1] > xs[0] so
	// leading duplicate x knots (e.g. [0, 0, 1, 2]) stay non-decreasing.
	const bool increasing = xs[n - 1] >= xs.front();
	if (increasing) {
		if (x < xs.front()) return ys.front();
		if (x >= xs[n - 1]) return ys[n - 1];

		// Right-continuous lookup matching TfunReader.hpp / Expression.cpp.
		auto endIt = xs.begin() + static_cast<std::ptrdiff_t>(n);
		auto it = std::upper_bound(xs.begin(), endIt, x);
		if (it == xs.begin()) return ys.front();
		if (it == endIt) return ys[n - 1];
		size_t i = static_cast<size_t>((it - xs.begin()) - 1);
		if (method == "step") {
			return ys[i];
		}

		return linearInterpolate(x, xs[i], xs[i + 1], ys[i], ys[i + 1]);
	}

	// Monotonically decreasing table
	if (x > xs.front()) return ys.front();
	if (x <= xs[n - 1]) return ys[n - 1];

	size_t i = 0;
	while ((i + 1) < (n - 1) && x <= xs[i + 1]) {
		++i;
	}

	if (method == "step") {
		return ys[i];
	}

	return linearInterpolate(x, xs[i], xs[i + 1], ys[i], ys[i + 1]);
}


GlobalFunction::GlobalFunction(string name,
		string funcExpression,
		vector <string> &varRefNames,
		vector <string> &varRefTypes,
		vector <string> &paramNames,
		System* /*s*/)
{
	if(varRefNames.size()!=varRefTypes.size()) {
		throw std::runtime_error("GlobalFunction '" + name + "': variable reference vectors do not match in size");
	}

	this->name = name;
	this->funcExpression = funcExpression;

	this->n_varRefs=varRefNames.size();
	this->varRefNames = new string[n_varRefs];
	this->varRefTypes = new string[n_varRefs];
	for(unsigned int vr=0; vr<n_varRefs; vr++) {
		this->varRefNames[vr]=varRefNames.at(vr);
		this->varRefTypes[vr]=varRefTypes.at(vr);
	}

	this->n_params=paramNames.size();
	this->paramNames = new string[n_params];
	for(unsigned int i=0; i<n_params; i++) {
		this->paramNames[i]=paramNames.at(i);
	}
	p=0;
	this->sysPtr = NULL;

	// AS-2021
	this->fileFunc = false;
	this->interpolationMethod = "linear";
	this->currInd = 0;
	this->dataLen = 0;
	this->counter = NULL;
	this->ctrType = "";
	this->ctrName = "";
	this->counterParamName = "";
	// AS-2021
}



GlobalFunction::~GlobalFunction()
{
	delete [] varRefNames;
	delete [] varRefTypes;
	delete [] paramNames;
	if(p!=NULL) delete p;
}




void GlobalFunction::prepareForSimulation(System *s)
{
	try {
		p=FuncFactory::create();
		for(unsigned int vr=0; vr<n_varRefs; vr++)
		{
			if(varRefTypes[vr]=="Observable") {
				Observable *obs = s->getObservableByName(varRefNames[vr]);
				if(obs==NULL) {
					throw std::runtime_error("GlobalFunction '" + this->name + "': observable '" + varRefNames[vr] + "' not found");
				}
				obs->addReferenceToMyself(p);
			} else if(varRefTypes[vr]=="Time") {
				// Time references are represented by the live System pointer below.
				// The XML loader keeps the schema reference in varRefTypes, while
				// direct AST construction uses setCounterFromTime().
				continue;
			} else {
				throw std::runtime_error("GlobalFunction '" + this->name + "': unrecognized argType '" + varRefTypes[vr] + "'");
			}
		}

		for(unsigned int i=0; i<n_params; i++) {
			p->DefineConst(paramNames[i],s->getParameter(paramNames[i]));
		}

		std::set<std::string> zeroArgumentCalls;
		for (unsigned int vr = 0; vr < n_varRefs; ++vr) {
			if (varRefTypes[vr] == "Observable") {
				zeroArgumentCalls.insert(varRefNames[vr]);
			}
		}

		if (this->ctrType == "System" || this->usesExpressionTime) {
			// Keep simulation time live throughout NFsim's event loop without
			// shadowing a user-declared parameter, observable, or function named t.
			double *currentTime = s->getCurrentTimePtr();
			p->DefineVar("time", currentTime);
			zeroArgumentCalls.insert("time");
			const bool tIsUserSymbol =
				s->hasParameter("t") ||
				s->getObservableByName("t") != nullptr ||
				s->getGlobalFunctionByName("t") != nullptr ||
				s->getCompositeFunctionByName("t") != nullptr ||
				s->getLocalFunctionByName("t") != nullptr;
			if (!tIsUserSymbol) {
				p->DefineVar("t", currentTime);
				zeroArgumentCalls.insert("t");
			}
		}

		if (this->fileFunc && !this->ctrName.empty()) {
			p->DefineConst(this->ctrName, 0.0);
		}
		if (s->hasExpressionDelays()) {
			for (std::size_t di = 0; di < s->getNumDelaySlots(); ++di) {
				p->DefineVar(s->getDelaySlotName(di), s->getDelaySlotValuePtr(di));
			}
		}
		p->SetExpr(normalizeZeroArgumentCalls(this->funcExpression, zeroArgumentCalls));

	}
	catch (mu::Parser::exception_type &e)
	{
		throw std::runtime_error("Error preparing GlobalFunction '" + name + "': " + e.GetMsg());
	}
}

void GlobalFunction::updateParameters(System *s) {
	//cout<<"Updating parameters for function: "<<name<<endl;
	for(unsigned int i=0; i<n_params; i++) {
		p->DefineConst(paramNames[i],s->getParameter(paramNames[i]));
	}

}




void GlobalFunction::attatchRxn(ReactionClass* /*r*/)
{
	//unsigned int n_rxns;
	//ReactionClass *rxns;

}





void GlobalFunction::printDetails()
{
	cout<<"Global Function: '"<< this->name << "()'"<<endl;
	cout<<" ="<<funcExpression<<endl;
	cout<<"   -Variable References:"<<endl;
	for(unsigned int vr=0; vr<n_varRefs; vr++) {
		cout<<"         "<<varRefTypes[vr]<<":  "<<varRefNames[vr]<<" = " << ""<<endl;
	}
	cout<<"   -Constant Parameters:"<<endl;
	for(unsigned int i=0; i<n_params; i++) {
		cout<<"         "<<paramNames[i]<<endl;
	}





//	// Get the map with the variables
//	mu::Parser::varmap_type variables = p->GetVar();
//	cout << (int)variables.size() << " variables."<<endl;
//	mu::Parser::varmap_type::const_iterator item = variables.begin();
//	// Query the variables
//	for (; item!=variables.end(); ++item)
//	{
//	  cout << "  Name: " << item->first << " Address: [0x" << item->second << "]  Value: "<< *(item->second)<<"\n";
//	}


	if(p!=0) {
		// AS-2021
		if (this->fileFunc==true) {
			this->fileUpdate();
		}
		// AS-2021
		cout<<"   Function currently evaluates to: "<<FuncFactory::Eval(p)<<endl;
	}
}

// AS-2021
void GlobalFunction::loadParamFile(string filePath) 
{
	string callerName = this->name + " in class GlobalFunction";
	NFutil::TimeSeries ts = NFutil::loadTimeSeries(filePath, callerName);
	this->data.push_back(ts.time);
	this->data.push_back(ts.values);
}

void GlobalFunction::addCounterPointer(double *counter){
	this->ctrType = "Observable";
	this->counter = counter;
}

void GlobalFunction::setCtrName(string name) {
	this->ctrName = name;
}

void GlobalFunction::setInterpolationMethod(string method) {
	string normalized = method;
	std::transform(normalized.begin(), normalized.end(), normalized.begin(),
		[](unsigned char c) { return static_cast<char>(std::tolower(c)); });
	if (normalized.empty()) normalized = "linear";
	if (normalized != "linear" && normalized != "step") {
		throw std::runtime_error("Unsupported TFUN interpolation method '" + method + "' in GlobalFunction '" + name + "'");
	}
	this->interpolationMethod = normalized;
}

void GlobalFunction::setCounterFromTime(System *s) {
	this->addSystemPointer(s);
}

void GlobalFunction::setCounterFromParameter(System *s, string paramName) {
	this->ctrType = "Parameter";
	this->sysPtr = s;
	this->counterParamName = paramName;
}

void GlobalFunction::addSystemPointer(System *s) {
	this->ctrType = "System";
	this->sysPtr = s;
}

void GlobalFunction::enableFileDependency(string filePath, string method) {
	try {
		this->loadParamFile(filePath);
	} catch (exception const & e) {
			throw std::runtime_error("Error preparing function " + name + " in class GlobalFunction!!\n" + std::string(e.what()));
	};
	// we just want to keep a record of this
	this->filePath = filePath;
	// this sets it up so that this function knows it's supposed
	// to be pulling values from a file
	this->fileFunc = true;
	// initialize internal index
	this->currInd = 0;
	// pull data lenght so we can reuse it
	this->dataLen = data[0].size();
	// set interpolation method if specified
	if (!method.empty()) {
		this->setInterpolationMethod(method);
	}
}

void GlobalFunction::enableInlineDependency(
	const vector<double> &xs,
	const vector<double> &ys,
	string method)
{
	this->data.clear();
	this->data.push_back(xs);
	this->data.push_back(ys);
	this->filePath = "<inline>";
	this->fileFunc = true;
	this->setInterpolationMethod(method);
	this->currInd = 0;
	this->dataLen = static_cast<int>(xs.size());
}

double GlobalFunction::getCounterValue() {
	double ctrVal = 0.0;
	if (ctrType == "Observable") {
		if (counter == NULL) {
			throw std::runtime_error("Observable TFUN counter pointer is null in GlobalFunction '" + name + "'");
		}
		ctrVal = (*counter);
	} else if (ctrType == "System") {
		if (this->sysPtr == NULL) {
			throw std::runtime_error("System TFUN counter pointer is null in GlobalFunction '" + name + "'");
		}
		ctrVal = this->sysPtr->getCurrentTime();
	} else if (ctrType == "Parameter") {
		if (this->sysPtr == NULL || this->counterParamName.empty()) {
			throw std::runtime_error("Parameter TFUN counter is not configured in GlobalFunction '" + name + "'");
		}
		ctrVal = this->sysPtr->getParameter(counterParamName);
	} else {
		throw std::runtime_error("TFUN counter type '" + ctrType + "' is not supported in GlobalFunction '" + name + "'");
	}
	return ctrVal;
}
void GlobalFunction::fileUpdate() {
	this->fileUpdate(this->getCounterValue());
}

void GlobalFunction::fileUpdate(double ctrVal) {
	if (data.size() < 2 || data[0].size() == 0) {
		throw std::runtime_error("Data for TFUN file update is empty or malformed in GlobalFunction '" + this->name + "'");
	}
	double y = tfun_interpolate_value(data[0], data[1], interpolationMethod, ctrVal);
	p->DefineConst(ctrName, y);
	return;
}
// AS-2021

void GlobalFunction::printDetails(System *s)
{
	cout<<"Global Function: '"<< this->name << "()'"<<endl;
	cout<<" ="<<funcExpression<<endl;
	cout<<"   -Variable References:"<<endl;
	for(unsigned int vr=0; vr<n_varRefs; vr++) {
		cout<<"         "<<varRefTypes[vr]<<":  "<<varRefNames[vr]<<" = ";
		// Printed on an error path (a negative rate law): a name the lookup
		// does not find is said so, rather than dereferenced.
		Observable *obs = s->getObservableByName(varRefNames[vr]);
		if (obs != 0)
			cout<<obs->getCount()<<endl;
		else
			cout<<"(not found)"<<endl;
	}
	cout<<"   -Constant Parameters:"<<endl;
	for(unsigned int i=0; i<n_params; i++) {
		cout<<"         "<<paramNames[i]<<" = " << s->getParameter(paramNames[i])<<endl;
	}

	
	if(p!=0) {
		// AS-2021
		if (this->fileFunc==true) {
			cout<<"   Function relies on file: "<<this->filePath<<endl;
			this->fileUpdate();
		}
		// AS-2021
		cout<<"   Function currently evaluates to: "<<FuncFactory::Eval(p)<<endl;
	}
}





StateCounter::StateCounter(string name, MoleculeType *mt, string stateName) {
	this->name=name;
	this->mt = mt;
	this->stateIndex = mt->getCompIndexFromName(stateName);
	this->value=0;

	//Make sure this is a state we can count on!
	if(!mt->isIntegerComponent(stateName)) {
		throw std::runtime_error("StateCounter '" + name + "' requires integer component '" + stateName + "' on '" + mt->getName() + "'");
	}
}
StateCounter::~StateCounter() {
	mt=0;
}

void StateCounter::add(Molecule *m) {
	if(m->getMoleculeType()==mt) {

	//	cout<<"matched moleculeType"<<endl;
		value+=m->getComponentState(stateIndex);
	//	cout<<"found component state: "<<m->getComponentState(stateIndex)<<endl;
	//	cout<<"updating v`alue to: "<< value<<endl;
	}
}


bool containsTimeExpression(const std::string &expression)
{
	std::size_t i = 0;
	const std::size_t n = expression.size();
	while (i < n) {
		unsigned char c = static_cast<unsigned char>(expression[i]);
		if (std::isalpha(c) || c == '_') {
			std::size_t start = i;
			while (i < n && (std::isalnum(static_cast<unsigned char>(expression[i])) ||
					expression[i] == '_'))
				++i;
			const std::string token = expression.substr(start, i - start);
			if (token == "time" || token == "t")
				return true;
		} else if (std::isdigit(c) || c == '.') {
			/* Skip numeric literals, including exponents such as 1e-3. */
			while (i < n && (std::isalnum(static_cast<unsigned char>(expression[i])) ||
					expression[i] == '.'))
				++i;
		} else {
			++i;
		}
	}
	return false;
}


// bngsim: see NFfunction.hh.
void GlobalFunction::markObservablesReadByLocalFunction(System *s) {
	for (unsigned int vr = 0; vr < n_varRefs; vr++) {
		if (varRefTypes[vr] != "Observable") continue;
		Observable *obs = s->getObservableByName(varRefNames[vr]);
		if (obs) obs->markReadByLocalFunction();
	}
	if (ctrObservable) ctrObservable->markReadByLocalFunction();
}
